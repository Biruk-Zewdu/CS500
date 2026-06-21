"""
ablation_common.py — shared model definitions + metric helpers for the
"does representation matter?" follow-up experiments (diffusability study).

This module is the single source of truth for:
  * the VQ-VAE / decoder / 3D-UNet / DDPM / DDIM classes, byte-for-byte
    compatible with the checkpoints written by tsdf/occupancy/triplane_modelnet40.py
    (same submodule + buffer names -> state_dicts load cleanly), and
  * the surface-extraction + generation-metric helpers used by eval_generation.py
    (MMD / Coverage / JSD in a native-per-representation surface space).

It defines ONLY classes and functions — importing it has no side effects, so the
new analysis scripts can `import ablation_common as C` without triggering any
training. Keep this file in sync with eval_generation.py if the architecture ever
changes.

Note: inference modules are switched to evaluation mode with `.train(False)`,
which is exactly equivalent to PyTorch's `.eval()`.

Used by:
  analyze_latents.py       (Idea 2 — training-free latent diffusability predictor)
  noise_robustness.py      (Idea 1 — decoder off-manifold robustness curves)
  truncation_sweep.py      (Idea 3 — TSDF truncation -> binary continuous axis)
  make_diffusability_report.py  (synthesis)
"""

import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from skimage.measure import marching_cubes
except Exception:  # surface extraction is optional for the pure-latent path
    marching_cubes = None


# ════════════════════════════════════════════════════════════════════════════
#  General utilities
# ════════════════════════════════════════════════════════════════════════════
DATA_ROOT = Path('data_modelnet')
REPS = ('tsdf', 'occupancy', 'triplane')


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def surf_level(rep: str) -> float:
    """Native marching-cubes iso-level for each representation."""
    return 0.5 if rep == 'occupancy' else 0.0   # tsdf & triplane share the TSDF target


# ════════════════════════════════════════════════════════════════════════════
#  Encoder + VQ bottleneck  (identical to the training scripts, incl. EMA so the
#  same class can be trained from scratch in truncation_sweep.py and also run in
#  evaluation mode for the frozen checkpoints)
# ════════════════════════════════════════════════════════════════════════════
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(min(32, out_ch), out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            ConvBlock(1, 32, 1), ConvBlock(32, 64, 2), ConvBlock(64, 128, 2),
            ConvBlock(128, 256, 2), ConvBlock(256, 256, 2),
        )

    def forward(self, x):
        return self.net(x)


class VQOut:
    """Lightweight result container (avoids a dataclass import)."""
    __slots__ = ('z_q', 'commit_loss', 'indices', 'usage')

    def __init__(self, z_q, commit_loss, indices, usage):
        self.z_q, self.commit_loss, self.indices, self.usage = z_q, commit_loss, indices, usage


class VQBottleneck(nn.Module):
    """EMA codebook with dead-code random restart (training-capable).
    In evaluation mode the EMA branch is skipped, so it is fully deterministic
    and matches the frozen-checkpoint behaviour of eval_generation.py."""

    def __init__(self, K=128, D=256, decay=0.99, eps=1e-5):
        super().__init__()
        self.K, self.D, self.decay, self.eps = K, D, decay, eps
        emb = F.normalize(torch.randn(K, D), dim=1)
        self.register_buffer('embedding', emb)
        self.register_buffer('cluster_size', torch.ones(K))
        self.register_buffer('embed_avg', emb.clone())

    def forward(self, z_e):
        B, D, H, W, L = z_e.shape
        flat = z_e.permute(0, 2, 3, 4, 1).contiguous().view(-1, D).float()
        dists = (flat.pow(2).sum(1, keepdim=True)
                 - 2 * flat @ self.embedding.t()
                 + self.embedding.pow(2).sum(1))
        idx = dists.argmin(1)
        z_q_flat = self.embedding[idx]
        if self.training:
            with torch.no_grad():
                one_hot = F.one_hot(idx, self.K).float()
                self.cluster_size.mul_(self.decay).add_(one_hot.sum(0), alpha=1 - self.decay)
                self.embed_avg.mul_(self.decay).add_(one_hot.t() @ flat, alpha=1 - self.decay)
                n = self.cluster_size.sum()
                smoothed = (self.cluster_size + self.eps) / (n + self.K * self.eps) * n
                self.embedding.copy_(self.embed_avg / smoothed.unsqueeze(1))
                dead = self.cluster_size < 0.5
                if dead.any():
                    nd = int(dead.sum().item())
                    ri = torch.randint(0, flat.shape[0], (nd,), device=flat.device)
                    self.embedding[dead] = flat[ri].detach()
                    self.cluster_size[dead] = 1.0
                    self.embed_avg[dead] = flat[ri].detach()
        commit_loss = F.mse_loss(z_q_flat.detach(), flat)
        z_q_st = flat + (z_q_flat - flat).detach()
        z_q = z_q_st.view(B, H, W, L, D).permute(0, 4, 1, 2, 3).contiguous()
        usage = idx.unique().numel() / self.K
        return VQOut(z_q, commit_loss, idx, usage)


# ════════════════════════════════════════════════════════════════════════════
#  Decoders (one per representation)
# ════════════════════════════════════════════════════════════════════════════
class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose3d(in_ch, out_ch, 4, stride=2, padding=1, bias=False),
            nn.GroupNorm(min(32, out_ch), out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class TSDFDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.up0, self.up1 = UpBlock(256, 256), UpBlock(256, 128)
        self.up2, self.up3 = UpBlock(128, 64), UpBlock(64, 32)
        self.head = nn.Sequential(nn.Conv3d(32, 1, 3, padding=1), nn.Tanh())

    def forward(self, z):
        return self.head(self.up3(self.up2(self.up1(self.up0(z)))))


class OccupancyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.up0, self.up1 = UpBlock(256, 256), UpBlock(256, 128)
        self.up2, self.up3 = UpBlock(128, 64), UpBlock(64, 32)
        self.head = nn.Conv3d(32, 1, 3, padding=1)   # raw logits

    def forward(self, z):
        return self.head(self.up3(self.up2(self.up1(self.up0(z)))))


class UpBlock2D(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose2d(i, o, 4, 2, 1, bias=False),
            nn.GroupNorm(min(32, o), o), nn.SiLU(inplace=True))

    def forward(self, x):
        return self.block(x)


class PlaneGen(nn.Module):
    def __init__(self, in_ch=256, c_plane=32):
        super().__init__()
        self.net = nn.Sequential(
            UpBlock2D(in_ch, 128), UpBlock2D(128, 64), UpBlock2D(64, 32),
            UpBlock2D(32, 32), nn.Conv2d(32, c_plane, 3, padding=1))

    def forward(self, x):
        return self.net(x)


class TriplaneDecoder(nn.Module):
    def __init__(self, c_plane=32, res=64):
        super().__init__()
        self.res = res
        self.gen_xy = PlaneGen(256, c_plane)
        self.gen_xz = PlaneGen(256, c_plane)
        self.gen_yz = PlaneGen(256, c_plane)
        self.mlp = nn.Sequential(nn.Linear(c_plane, 64), nn.SiLU(),
                                 nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))
        self._full = None

    def make_planes(self, z_d):
        return self.gen_xy(z_d.mean(4)), self.gen_xz(z_d.mean(3)), self.gen_yz(z_d.mean(2))

    @staticmethod
    def _sample(plane, ca, cb):
        B, N = ca.shape
        grid = torch.stack([cb, ca], dim=-1).view(B, N, 1, 2)
        return F.grid_sample(plane, grid, mode='bilinear', align_corners=True).squeeze(-1)

    def query(self, planes, coords):
        p_xy, p_xz, p_yz = planes
        cx, cy, cz = coords[..., 0], coords[..., 1], coords[..., 2]
        f = self._sample(p_xy, cx, cy) + self._sample(p_xz, cx, cz) + self._sample(p_yz, cy, cz)
        return torch.tanh(self.mlp(f.permute(0, 2, 1))).squeeze(-1)

    def forward(self, z_d, coords):
        return self.query(self.make_planes(z_d), coords)

    def full_coords(self, device):
        if self._full is None or self._full.device != device:
            lin = torch.linspace(-1, 1, self.res, device=device)
            gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing='ij')
            self._full = torch.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)], -1)
        return self._full

    @torch.no_grad()
    def decode_full(self, z_d, chunk=32768):
        planes = self.make_planes(z_d)
        B = z_d.shape[0]
        coords = self.full_coords(z_d.device)
        N = coords.shape[0]
        cc = coords.unsqueeze(0).expand(B, -1, -1)
        out = torch.empty(B, N, device=z_d.device)
        for s in range(0, N, chunk):
            out[:, s:s + chunk] = self.query(planes, cc[:, s:s + chunk])
        return out.view(B, 1, self.res, self.res, self.res)


def make_decoder(rep):
    return {'tsdf': TSDFDecoder, 'occupancy': OccupancyDecoder, 'triplane': TriplaneDecoder}[rep]()


class VQVAE(nn.Module):
    """Encoder -> VQ -> proj(256->8) -> unproj(8->256) -> decoder.
    Submodule names (encoder/vq/proj/unproj/decoder) match every saved checkpoint."""

    def __init__(self, rep, K=128, latent_ch=8):
        super().__init__()
        self.rep = rep
        self.encoder = Encoder()
        self.vq = VQBottleneck(K=K)
        self.proj = nn.Conv3d(256, latent_ch, 1)
        self.unproj = nn.Conv3d(latent_ch, 256, 1)
        self.decoder = make_decoder(rep)

    # --- training path (used by truncation_sweep.py for the TSDF variant) ---
    def forward(self, x, coords=None):
        z_e = self.encoder(x)
        vqo = self.vq(z_e)
        z_c = self.proj(vqo.z_q)
        z_d = self.unproj(z_c)
        if self.rep == 'triplane':
            pred = self.decoder(z_d, coords)
        else:
            pred = self.decoder(z_d)
        return pred, vqo, z_c

    @torch.no_grad()
    def encode(self, x):
        return self.proj(self.vq(self.encoder(x)).z_q)        # (B, 8, 4, 4, 4)

    @torch.no_grad()
    def encode_indices(self, x):
        """Return the codebook index grid (B, 4, 4, 4) for codebook-usage stats."""
        vqo = self.vq(self.encoder(x))
        B = x.shape[0]
        return vqo.indices.view(B, 4, 4, 4)

    @torch.no_grad()
    def decode(self, z_c):
        z_d = self.unproj(z_c)
        if self.rep == 'triplane':
            return self.decoder.decode_full(z_d)
        return self.decoder(z_d)

    @torch.no_grad()
    def decode_field(self, z_c):
        """Decode to the *displayable* field: probability for occupancy, signed
        field for tsdf/triplane. Surface is then `surf_level(rep)`."""
        out = self.decode(z_c)
        if self.rep == 'occupancy':
            out = torch.sigmoid(out)
        return out


# ════════════════════════════════════════════════════════════════════════════
#  Diffusion (DDPM schedule + 3D-UNet + DDIM sampler) — identical across reps
# ════════════════════════════════════════════════════════════════════════════
class DDPM(nn.Module):
    def __init__(self, T=1000, beta_start=1e-4, beta_end=0.02):
        super().__init__()
        betas = torch.linspace(beta_start, beta_end, T)
        a_bar = torch.cumprod(1.0 - betas, 0)
        self.T = T
        self.register_buffer('betas', betas)
        self.register_buffer('a_bar', a_bar)
        self.register_buffer('sqrt_a', a_bar.sqrt())
        self.register_buffer('sqrt_1a', (1 - a_bar).sqrt())

    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)

        def c(buf):
            return buf[t].view(-1, *([1] * (x0.ndim - 1)))
        return c(self.sqrt_a) * x0 + c(self.sqrt_1a) * noise, noise

    def p_loss(self, model, x0):
        t = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)
        xt, e = self.q_sample(x0, t)
        return F.mse_loss(model(xt, t), e)


class TimeEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim * 4))

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        a = t[:, None].float() * freqs[None]
        return self.mlp(torch.cat([a.sin(), a.cos()], -1))


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, tdim):
        super().__init__()
        self.n1 = nn.GroupNorm(min(32, in_ch), in_ch)
        self.c1 = nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False)
        self.n2 = nn.GroupNorm(min(32, out_ch), out_ch)
        self.c2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.act = nn.SiLU()
        self.tproj = nn.Linear(tdim, out_ch * 2)
        self.skip = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x, te):
        h = self.c1(self.act(self.n1(x)))
        sc, sh = self.tproj(self.act(te)).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).chunk(2, 1)
        h = self.act(self.n2(h) * (1 + sc) + sh)
        return self.c2(h) + self.skip(x)


class UNet3D(nn.Module):
    def __init__(self, in_ch=8, base=64):
        super().__init__()
        tdim = base * 4
        self.temb = TimeEmb(base)
        self.d0 = ResBlock(in_ch, base, tdim)
        self.d1 = ResBlock(base, base * 2, tdim)
        self.b0 = ResBlock(base * 2, base * 4, tdim)
        self.b1 = ResBlock(base * 4, base * 2, tdim)
        self.u1 = ResBlock(base * 4, base * 2, tdim)
        self.u0 = ResBlock(base * 3, base, tdim)
        self.out = nn.Sequential(nn.GroupNorm(min(32, base), base), nn.SiLU(), nn.Conv3d(base, in_ch, 1))

    def forward(self, x, t):
        te = self.temb(t)
        h0 = self.d0(x, te)
        h1 = self.d1(h0, te)
        h = self.b0(h1, te)
        h = self.b1(h, te)
        h = self.u1(torch.cat([h, h1], 1), te)
        h = self.u0(torch.cat([h, h0], 1), te)
        return self.out(h)


class DDIMSampler:
    def __init__(self, ddpm, steps=50):
        self.ddpm, self.steps = ddpm, steps
        step = ddpm.T // steps
        self.ts = list(range(ddpm.T - 1, -1, -step))[:steps]

    @torch.no_grad()
    def sample(self, model, shape, device, eta=0.0):
        abar = self.ddpm.a_bar
        x = torch.randn(shape, device=device)
        for i, t_cur in enumerate(self.ts):
            t_prv = self.ts[i + 1] if i + 1 < len(self.ts) else -1
            at = abar[t_cur]
            ap = abar[t_prv] if t_prv >= 0 else torch.ones(1, device=device)
            tb = torch.full((shape[0],), t_cur, device=device, dtype=torch.long)
            eps = model(x, tb)
            x0p = ((x - (1 - at).sqrt() * eps) / at.sqrt()).clamp(-1, 1)
            sigma = eta * ((1 - ap) / (1 - at)).sqrt() * (1 - at / ap).sqrt()
            x = ap.sqrt() * x0p + (1 - ap - sigma ** 2).sqrt() * eps + sigma * torch.randn_like(x)
        return x


# ════════════════════════════════════════════════════════════════════════════
#  Checkpoint / latent loading
# ════════════════════════════════════════════════════════════════════════════
def ckpt_paths(rep, results_root=Path('results')):
    base = results_root / rep / 'checkpoints'
    return {
        'vqvae': base / 'vqvae' / 'vqvae_final.pt',
        'unet': base / 'diffusion' / 'unet_final.pt',
        'lat_mean': base / 'vqvae' / 'lat_mean.npy',
        'lat_std': base / 'vqvae' / 'lat_std.npy',
    }


def load_vqvae(rep, device, results_root=Path('results')):
    p = ckpt_paths(rep, results_root)['vqvae']
    if not p.exists():
        raise FileNotFoundError(
            f'VQ-VAE checkpoint not found: {p}\n'
            f'  -> run {rep}_modelnet40.py once on the GPU box to produce it '
            f'(it is saved automatically at the end of stage 1).')
    m = VQVAE(rep).to(device).train(False)
    m.load_state_dict(torch.load(str(p), map_location=device))
    return m


def load_unet(rep, device, results_root=Path('results')):
    p = ckpt_paths(rep, results_root)['unet']
    if not p.exists():
        return None
    m = UNet3D(in_ch=8).to(device).train(False)
    m.load_state_dict(torch.load(str(p), map_location=device)['unet'])
    return m


def load_lat_stats(rep, results_root=Path('results')):
    p = ckpt_paths(rep, results_root)
    mean = float(np.load(str(p['lat_mean'])))
    std = float(np.load(str(p['lat_std'])))
    return mean, std


def latent_dir(rep, data_root=DATA_ROOT):
    tag = 'occ' if rep == 'occupancy' else rep
    return data_root / 'latents' / f'{tag}_64'


def load_latent_stack(rep, data_root=DATA_ROOT, min_n=16):
    """Return (X, ids): X is (N, C, 4, 4, 4) float32 of the saved train latents.
    Zero-byte / corrupt files are skipped (this machine has empty placeholders)."""
    d = latent_dir(rep, data_root)
    arrs, ids = [], []
    for f in sorted(d.glob('*.npy')):
        try:
            arrs.append(np.load(str(f)))
            ids.append(f.stem)
        except Exception:
            continue
    if len(arrs) < min_n:
        raise FileNotFoundError(
            f'Only {len(arrs)} valid latents under {d} (need >= {min_n}).')
    return np.stack(arrs).astype(np.float32), ids


def list_split_ids(split, data_root=DATA_ROOT):
    return [s for s in (data_root / 'splits' / f'{split}.txt').read_text().splitlines() if s]


# ════════════════════════════════════════════════════════════════════════════
#  Surface extraction + reconstruction metrics
# ════════════════════════════════════════════════════════════════════════════
def field_to_occ(field_np, rep):
    return (field_np >= 0.5) if rep == 'occupancy' else (field_np <= 0.0)


def field_to_pc(field_np, rep, n=2048, seed=None):
    """Decoded field -> surface point cloud at the representation's native level."""
    if marching_cubes is None:
        raise RuntimeError('scikit-image is required for surface extraction')
    try:
        verts, _, _, _ = marching_cubes(field_np, level=surf_level(rep))
        if len(verts) == 0:
            return None
        verts = verts / np.array(field_np.shape)             # normalize to [0,1]^3
        rng = np.random.default_rng(seed) if seed is not None else np.random
        idx = rng.choice(len(verts), n, replace=(len(verts) < n))
        return verts[idx].astype(np.float32)
    except Exception:
        return None


def gt_field(sid, rep, data_root=DATA_ROOT):
    sub = 'voxel_64' if rep == 'occupancy' else 'tsdf_64'    # triplane uses TSDF GT
    return np.load(str(data_root / 'processed' / sub / f'{sid}.npy')).astype(np.float32)


def gt_voxel(sid, data_root=DATA_ROOT):
    return np.load(str(data_root / 'processed' / 'voxel_64' / f'{sid}.npy'))


def chamfer_np(p1, p2, device):
    a, b = torch.from_numpy(p1).to(device), torch.from_numpy(p2).to(device)
    d = torch.cdist(a, b)
    return (d.min(1).values.mean() + d.min(0).values.mean()).item()


def iou_grid(pred_occ, gt_vox):
    p = pred_occ.astype(float)
    g = (gt_vox > 0).astype(float)
    return float((p * g).sum() / (((p + g) > 0).sum() + 1e-9))


# ════════════════════════════════════════════════════════════════════════════
#  Generation metrics (MMD / Coverage / JSD) — mirrors eval_generation.py
# ════════════════════════════════════════════════════════════════════════════
def cd_row(gen_pc, ref_stack, device, chunk=20):
    g = torch.from_numpy(gen_pc).to(device).unsqueeze(0)
    out = torch.empty(ref_stack.shape[0], device=device)
    for s in range(0, ref_stack.shape[0], chunk):
        rb = ref_stack[s:s + chunk]
        gb = g.expand(rb.shape[0], -1, -1)
        d = torch.cdist(gb, rb)
        out[s:s + chunk] = d.min(2).values.mean(1) + d.min(1).values.mean(1)
    return out


def occ_histogram(pcs, grid=28):
    H = np.zeros((grid, grid, grid), dtype=np.float64)
    for pc in pcs:
        idx = np.clip((pc * grid).astype(int), 0, grid - 1)
        np.add.at(H, (idx[:, 0], idx[:, 1], idx[:, 2]), 1.0)
    return H


def jsd(Hp, Hq):
    P = Hp.flatten().astype(np.float64) + 1e-12
    Q = Hq.flatten().astype(np.float64) + 1e-12
    P /= P.sum()
    Q /= Q.sum()
    M = 0.5 * (P + Q)

    def kl(A, B):
        return np.sum(A * np.log2(A / B))
    return float(0.5 * kl(P, M) + 0.5 * kl(Q, M))


def compute_gen_metrics(gen_pcs, ref_stack, ref_hist, device, grid=28):
    """gen_pcs: list of (P,3) arrays. ref_stack: (R,P,3) tensor. Returns dict."""
    R = ref_stack.shape[0]
    CD = torch.stack([cd_row(pc, ref_stack, device) for pc in gen_pcs], dim=0)  # [G, R]
    mmd = CD.min(0).values.mean().item()
    cov = CD.argmin(1).unique().numel() / R
    gen_hist = occ_histogram(gen_pcs, grid)
    return {'mmd': mmd, 'cov': cov, 'jsd': jsd(gen_hist, ref_hist), 'valid': len(gen_pcs)}


def build_reference(rep, ids, device, n_points=2048, grid=28):
    """Reference point clouds + occupancy histogram from GT test shapes."""
    ref_pcs = []
    for sid in ids:
        pc = field_to_pc(gt_field(sid, rep), rep, n=n_points)
        if pc is not None:
            ref_pcs.append(pc)
    ref_stack = torch.from_numpy(np.stack(ref_pcs)).to(device)
    return ref_pcs, ref_stack, occ_histogram(ref_pcs, grid)
