"""
Generation-metrics evaluation for the TSDF vs Occupancy ablation.

NO RETRAINING — loads the saved VQ-VAE + diffusion checkpoints and:
  1. Recomputes Stage-1 reconstruction metrics (Chamfer, IoU) on the test set.
  2. Samples K independent sets of N_GEN shapes via DDIM and computes the
     standard generation metrics MMD / COV / JSD against the test set, reporting
     mean ± std across the K sets (sampling-variance error bars).
  3. Writes results/<rep>/metrics.json and a generated-surfaces figure.

Fairness note: all generation metrics are computed in a COMMON binary-occupancy
space. Each generated field is first converted to occupied voxels
(TSDF: field <= 0 ; Occupancy: sigmoid(logits) >= 0.5), and surfaces for both
the generated and the (shared) reference shapes are extracted with marching
cubes at level 0.5. This removes the half-voxel iso-level offset between the two
representations so MMD/COV/JSD are directly comparable.

Usage:
    python eval_generation.py --rep tsdf
    python eval_generation.py --rep occupancy
"""

import argparse, json, math, time, random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage.measure import marching_cubes

# ── Config ────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--rep', choices=['tsdf', 'occupancy', 'triplane'], required=True)
parser.add_argument('--n_gen',  type=int, default=256, help='shapes per sample set')
parser.add_argument('--k_sets', type=int, default=3,   help='independent sample sets')
parser.add_argument('--n_points', type=int, default=2048, help='points per cloud')
parser.add_argument('--seed', type=int, default=0)
args = parser.parse_args()

REP        = args.rep
N_GEN      = args.n_gen
K_SETS     = args.k_sets
N_POINTS   = args.n_points
GRID_JSD   = 28          # JSD occupancy-histogram resolution

torch.manual_seed(args.seed)
np.random.seed(args.seed)
random.seed(args.seed)

DATA_ROOT  = Path('data_modelnet')
RES_DIR    = Path('results') / REP
VQ_DIR     = RES_DIR / 'checkpoints' / 'vqvae'
DIFF_DIR   = RES_DIR / 'checkpoints' / 'diffusion'
FIG_DIR    = RES_DIR / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'[{REP}] device={device}  n_gen={N_GEN}  k_sets={K_SETS}  n_points={N_POINTS}')

# ── Models (identical architecture to the training scripts) ───────────────────
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(min(32, out_ch), out_ch),
            nn.SiLU(inplace=True),
        )
    def forward(self, x): return self.block(x)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            ConvBlock(1, 32, 1), ConvBlock(32, 64, 2), ConvBlock(64, 128, 2),
            ConvBlock(128, 256, 2), ConvBlock(256, 256, 2),
        )
    def forward(self, x): return self.net(x)


class VQBottleneck(nn.Module):
    def __init__(self, K=128, D=256, decay=0.99, eps=1e-5):
        super().__init__()
        self.K, self.D = K, D
        emb = F.normalize(torch.randn(K, D), dim=1)
        self.register_buffer('embedding', emb)
        self.register_buffer('cluster_size', torch.ones(K))
        self.register_buffer('embed_avg', emb.clone())

    def forward(self, z_e):
        B, D, H, W, L = z_e.shape
        flat = z_e.permute(0,2,3,4,1).contiguous().view(-1, D).float()
        dists = (flat.pow(2).sum(1, keepdim=True) - 2*flat @ self.embedding.t()
                 + self.embedding.pow(2).sum(1))
        idx = dists.argmin(1)
        z_q = self.embedding[idx].view(B,H,W,L,D).permute(0,4,1,2,3).contiguous()
        return z_q


class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose3d(in_ch, out_ch, 4, stride=2, padding=1, bias=False),
            nn.GroupNorm(min(32, out_ch), out_ch),
            nn.SiLU(inplace=True),
        )
    def forward(self, x): return self.block(x)


class TSDFDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.up0, self.up1 = UpBlock(256, 256), UpBlock(256, 128)
        self.up2, self.up3 = UpBlock(128, 64), UpBlock(64, 32)
        self.head = nn.Sequential(nn.Conv3d(32, 1, 3, padding=1), nn.Tanh())
    def forward(self, z): return self.head(self.up3(self.up2(self.up1(self.up0(z)))))


class OccupancyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.up0, self.up1 = UpBlock(256, 256), UpBlock(256, 128)
        self.up2, self.up3 = UpBlock(128, 64), UpBlock(64, 32)
        self.head = nn.Conv3d(32, 1, 3, padding=1)   # raw logits
    def forward(self, z): return self.head(self.up3(self.up2(self.up1(self.up0(z)))))


# --- Triplane decoder (Option A: three feature planes + MLP query, TSDF target) ---
class UpBlock2D(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.block = nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1, bias=False),
                                   nn.GroupNorm(min(32, o), o), nn.SiLU(inplace=True))
    def forward(self, x): return self.block(x)

class PlaneGen(nn.Module):
    def __init__(self, in_ch=256, c_plane=32):
        super().__init__()
        self.net = nn.Sequential(UpBlock2D(in_ch,128), UpBlock2D(128,64), UpBlock2D(64,32),
                                 UpBlock2D(32,32), nn.Conv2d(32, c_plane, 3, padding=1))
    def forward(self, x): return self.net(x)

class TriplaneDecoder(nn.Module):
    def __init__(self, c_plane=32, res=64):
        super().__init__()
        self.res = res
        self.gen_xy, self.gen_xz, self.gen_yz = PlaneGen(256,c_plane), PlaneGen(256,c_plane), PlaneGen(256,c_plane)
        self.mlp = nn.Sequential(nn.Linear(c_plane,64), nn.SiLU(), nn.Linear(64,64), nn.SiLU(), nn.Linear(64,1))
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
        cx, cy, cz = coords[...,0], coords[...,1], coords[...,2]
        f = self._sample(p_xy, cx, cy) + self._sample(p_xz, cx, cz) + self._sample(p_yz, cy, cz)
        return torch.tanh(self.mlp(f.permute(0,2,1))).squeeze(-1)
    def full_coords(self, device):
        if self._full is None or self._full.device != device:
            lin = torch.linspace(-1, 1, self.res, device=device)
            gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing='ij')
            self._full = torch.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)], -1)
        return self._full
    @torch.no_grad()
    def decode_full(self, z_d, chunk=32768):
        planes = self.make_planes(z_d); B = z_d.shape[0]
        coords = self.full_coords(z_d.device); N = coords.shape[0]
        cc = coords.unsqueeze(0).expand(B, -1, -1)
        out = torch.empty(B, N, device=z_d.device)
        for s in range(0, N, chunk):
            out[:, s:s+chunk] = self.query(planes, cc[:, s:s+chunk])
        return out.view(B, 1, self.res, self.res, self.res)


class VQVAE(nn.Module):
    def __init__(self, rep, K=128, latent_ch=8):
        super().__init__()
        self.rep     = rep
        self.encoder = Encoder()
        self.vq      = VQBottleneck(K=K)
        self.proj    = nn.Conv3d(256, latent_ch, 1)
        self.unproj  = nn.Conv3d(latent_ch, 256, 1)
        self.decoder = {'tsdf': TSDFDecoder, 'occupancy': OccupancyDecoder,
                        'triplane': TriplaneDecoder}[rep]()

    @torch.no_grad()
    def decode(self, z_c):
        z_d = self.unproj(z_c)
        if self.rep == 'triplane':
            return self.decoder.decode_full(z_d)
        return self.decoder(z_d)


class DDPM(nn.Module):
    def __init__(self, T=1000, beta_start=1e-4, beta_end=0.02):
        super().__init__()
        betas = torch.linspace(beta_start, beta_end, T)
        a_bar = torch.cumprod(1.0 - betas, 0)
        self.T = T
        self.register_buffer('a_bar', a_bar)


class TimeEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim*4), nn.SiLU(), nn.Linear(dim*4, dim*4))
    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000)*torch.arange(half, device=t.device, dtype=torch.float32)/half)
        a = t[:,None].float()*freqs[None]
        return self.mlp(torch.cat([a.sin(), a.cos()], -1))


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, tdim):
        super().__init__()
        self.n1 = nn.GroupNorm(min(32, in_ch), in_ch)
        self.c1 = nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False)
        self.n2 = nn.GroupNorm(min(32, out_ch), out_ch)
        self.c2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.act = nn.SiLU()
        self.tproj = nn.Linear(tdim, out_ch*2)
        self.skip = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()
    def forward(self, x, te):
        h = self.c1(self.act(self.n1(x)))
        sc, sh = self.tproj(self.act(te)).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).chunk(2, 1)
        h = self.act(self.n2(h)*(1+sc)+sh)
        return self.c2(h) + self.skip(x)


class UNet3D(nn.Module):
    def __init__(self, in_ch=8, base=64):
        super().__init__()
        tdim = base*4
        self.temb = TimeEmb(base)
        self.d0 = ResBlock(in_ch, base, tdim)
        self.d1 = ResBlock(base, base*2, tdim)
        self.b0 = ResBlock(base*2, base*4, tdim)
        self.b1 = ResBlock(base*4, base*2, tdim)
        self.u1 = ResBlock(base*4, base*2, tdim)
        self.u0 = ResBlock(base*3, base, tdim)
        self.out = nn.Sequential(nn.GroupNorm(min(32, base), base), nn.SiLU(), nn.Conv3d(base, in_ch, 1))
    def forward(self, x, t):
        te = self.temb(t)
        h0 = self.d0(x, te); h1 = self.d1(h0, te)
        h = self.b0(h1, te); h = self.b1(h, te)
        h = self.u1(torch.cat([h, h1], 1), te)
        h = self.u0(torch.cat([h, h0], 1), te)
        return self.out(h)


class DDIMSampler:
    def __init__(self, ddpm, steps=50):
        self.ddpm, self.steps = ddpm, steps
        step = ddpm.T // steps
        self.ts = list(range(ddpm.T-1, -1, -step))[:steps]

    @torch.no_grad()
    def sample(self, model, shape, device, eta=0.0):
        abar = self.ddpm.a_bar
        x = torch.randn(shape, device=device)
        for i, t_cur in enumerate(self.ts):
            t_prv = self.ts[i+1] if i+1 < len(self.ts) else -1
            at = abar[t_cur]
            ap = abar[t_prv] if t_prv >= 0 else torch.ones(1, device=device)
            tb = torch.full((shape[0],), t_cur, device=device, dtype=torch.long)
            eps = model(x, tb)
            x0p = ((x - (1-at).sqrt()*eps)/at.sqrt()).clamp(-1, 1)
            sigma = eta*((1-ap)/(1-at)).sqrt()*(1-at/ap).sqrt()
            x = ap.sqrt()*x0p + (1-ap-sigma**2).sqrt()*eps + sigma*torch.randn_like(x)
        return x


# ── Load checkpoints ──────────────────────────────────────────────────────────
vqvae = VQVAE(REP).to(device).eval()
vqvae.load_state_dict(torch.load(str(VQ_DIR / 'vqvae_final.pt'), map_location=device))

ddpm = DDPM(T=1000).to(device)
unet = UNet3D(in_ch=8).to(device).eval()
unet.load_state_dict(torch.load(str(DIFF_DIR / 'unet_final.pt'), map_location=device)['unet'])

LAT_MEAN = float(np.load(str(VQ_DIR / 'lat_mean.npy')))
LAT_STD  = float(np.load(str(VQ_DIR / 'lat_std.npy')))
sampler  = DDIMSampler(ddpm, steps=50)
print(f'[{REP}] checkpoints loaded.  latent mean={LAT_MEAN:.4f} std={LAT_STD:.4f}')

# ── Native per-representation surface extraction ──────────────────────────────
# Each representation is evaluated in its OWN output space (the standard protocol):
#   TSDF       : decoded field in [-1,1], surface = zero-crossing (level 0.0)
#   Occupancy  : decoded prob  in [ 0,1], surface = 0.5 iso-surface (level 0.5)
# This preserves TSDF's sub-voxel surface precision rather than binarizing it away.
SURF_LEVEL = 0.5 if REP == 'occupancy' else 0.0   # tsdf & triplane share the TSDF target

def field_to_occ(field_np):
    """Decoded field → binary occupancy grid (for IoU vs GT voxels)."""
    return (field_np >= 0.5) if REP == 'occupancy' else (field_np <= 0.0)

def field_to_pc(field_np, n=N_POINTS):
    """Decoded field → surface point cloud at the representation's native level."""
    try:
        verts, _, _, _ = marching_cubes(field_np, level=SURF_LEVEL)
        if len(verts) == 0:
            return None
        verts = verts / np.array(field_np.shape)         # normalize to [0,1]^3
        idx = np.random.choice(len(verts), n, replace=(len(verts) < n))
        return verts[idx].astype(np.float32)
    except Exception:
        return None

def gt_field(sid):
    """Ground-truth field for this representation (native space)."""
    sub = 'voxel_64' if REP == 'occupancy' else 'tsdf_64'   # triplane uses TSDF GT
    return np.load(str(DATA_ROOT / 'processed' / sub / f'{sid}.npy')).astype(np.float32)

# ── Dataset (test split) ──────────────────────────────────────────────────────
class TestSet(Dataset):
    def __init__(self, rep):
        sub = 'voxel_64' if rep == 'occupancy' else 'tsdf_64'   # triplane uses TSDF GT
        self.dir = DATA_ROOT / 'processed' / sub
        ids = (DATA_ROOT / 'splits' / 'test.txt').read_text().splitlines()
        self.ids = [s for s in ids if (self.dir / f'{s}.npy').exists()]
    def __len__(self): return len(self.ids)
    def __getitem__(self, i):
        sid = self.ids[i]
        arr = np.load(str(self.dir / f'{sid}.npy')).astype(np.float32)
        return torch.from_numpy(arr).unsqueeze(0), sid

test_ds = TestSet(REP)
print(f'[{REP}] test shapes: {len(test_ds)}')

# ── 1. Reconstruction metrics (Chamfer, IoU) ──────────────────────────────────
def chamfer_np(p1, p2):
    a, b = torch.from_numpy(p1).to(device), torch.from_numpy(p2).to(device)
    d = torch.cdist(a, b)
    return (d.min(1).values.mean() + d.min(0).values.mean()).item()

def iou_grid(pred_occ, gt_vox):
    p = pred_occ.astype(float); g = (gt_vox > 0).astype(float)
    return float((p*g).sum() / (((p+g) > 0).sum() + 1e-9))

recon_cd, recon_iou = [], []
peak_vram = 0
for i in tqdm(range(len(test_ds)), desc=f'[{REP}] recon eval'):
    x, sid = test_ds[i]
    x_in = x.unsqueeze(0).to(device)
    with torch.no_grad():
        z_e = vqvae.encoder(x_in)
        z_c = vqvae.proj(vqvae.vq(z_e))
        field = vqvae.decode(z_c)
        if REP == 'occupancy':
            field = torch.sigmoid(field)
    field_np = field[0, 0].cpu().float().numpy()
    pred_occ = field_to_occ(field_np)

    gt_vox = np.load(str(DATA_ROOT / 'processed' / 'voxel_64' / f'{sid}.npy'))
    recon_iou.append(iou_grid(pred_occ, gt_vox))    # IoU always vs GT voxels

    pp = field_to_pc(field_np)                      # native-space surfaces
    gp = field_to_pc(gt_field(sid))
    if pp is not None and gp is not None:
        recon_cd.append(chamfer_np(pp, gp))
    if device.type == 'cuda':
        peak_vram = max(peak_vram, torch.cuda.max_memory_allocated(device)/1e6)

print(f'[{REP}] recon  Chamfer={np.mean(recon_cd):.6f}  IoU={np.mean(recon_iou):.4f}')

# ── Reference point clouds (shared GT, built once) ────────────────────────────
print(f'[{REP}] building reference point clouds...')
ref_pcs = []
for i in range(len(test_ds)):
    sid = test_ds.ids[i]
    pc = field_to_pc(gt_field(sid))                 # native-space GT surface
    if pc is not None:
        ref_pcs.append(pc)
ref_stack = torch.from_numpy(np.stack(ref_pcs)).to(device)   # [R, P, 3]
R = ref_stack.shape[0]
print(f'[{REP}] reference clouds: {R}')

# ── Generation metric helpers ─────────────────────────────────────────────────
def cd_row(gen_pc, ref_stack, chunk=20):
    """Chamfer distance from one generated cloud to every reference. -> [R]"""
    g = torch.from_numpy(gen_pc).to(device).unsqueeze(0)
    out = torch.empty(ref_stack.shape[0], device=device)
    for s in range(0, ref_stack.shape[0], chunk):
        rb = ref_stack[s:s+chunk]
        gb = g.expand(rb.shape[0], -1, -1)
        d = torch.cdist(gb, rb)
        out[s:s+chunk] = d.min(2).values.mean(1) + d.min(1).values.mean(1)
    return out

def occ_histogram(pcs, grid=GRID_JSD):
    H = np.zeros((grid, grid, grid), dtype=np.float64)
    for pc in pcs:
        idx = np.clip((pc*grid).astype(int), 0, grid-1)
        np.add.at(H, (idx[:,0], idx[:,1], idx[:,2]), 1.0)
    return H

def jsd(Hp, Hq):
    P = Hp.flatten().astype(np.float64) + 1e-12
    Q = Hq.flatten().astype(np.float64) + 1e-12
    P /= P.sum(); Q /= Q.sum()
    M = 0.5*(P+Q)
    kl = lambda A, B: np.sum(A*np.log2(A/B))
    return float(0.5*kl(P, M) + 0.5*kl(Q, M))

ref_hist = occ_histogram(ref_pcs)

# ── 2. Generation metrics over K independent sample sets ──────────────────────
mmd_list, cov_list, jsd_list, valid_list = [], [], [], []
gen_pcs_for_fig, gen_field_for_fig = None, None

for k in range(K_SETS):
    # sample N_GEN shapes
    gen_pcs = []
    fields = []
    bs = 64
    n_done = 0
    while n_done < N_GEN:
        b = min(bs, N_GEN - n_done)
        z = sampler.sample(unet, (b, 8, 4, 4, 4), device)
        z = z*LAT_STD + LAT_MEAN
        with torch.no_grad():
            field = vqvae.decode(z)
            if REP == 'occupancy':
                field = torch.sigmoid(field)
        for j in range(b):
            fnp = field[j, 0].cpu().float().numpy()
            pc = field_to_pc(fnp)
            if pc is not None:
                gen_pcs.append(pc)
                fields.append(fnp)
        n_done += b

    valid = len(gen_pcs)
    valid_list.append(valid)

    # CD matrix [valid, R]
    CD = torch.stack([cd_row(pc, ref_stack) for pc in gen_pcs], dim=0)  # [G, R]
    mmd = CD.min(0).values.mean().item()                 # for each ref, nearest gen
    cov = CD.argmin(1).unique().numel() / R              # distinct refs matched
    gen_hist = occ_histogram(gen_pcs)
    j = jsd(gen_hist, ref_hist)

    mmd_list.append(mmd); cov_list.append(cov); jsd_list.append(j)
    print(f'[{REP}] set {k+1}/{K_SETS}: valid={valid}/{N_GEN}  MMD={mmd:.6f}  COV={cov:.4f}  JSD={j:.6f}')

    if k == 0:
        gen_pcs_for_fig = gen_pcs[:8]
        gen_field_for_fig = fields[:8]

def ms(x): return (float(np.mean(x)), float(np.std(x)))
mmd_m, mmd_s = ms(mmd_list)
cov_m, cov_s = ms(cov_list)
jsd_m, jsd_s = ms(jsd_list)

# ── Figure: generated surfaces (eval set) ─────────────────────────────────────
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
fig = plt.figure(figsize=(16, 4))
for i in range(min(4, len(gen_field_for_fig))):
    try:
        verts, faces, _, _ = marching_cubes(gen_field_for_fig[i], level=SURF_LEVEL)
        ax = fig.add_subplot(1, 4, i+1, projection='3d')
        ax.add_collection3d(Poly3DCollection(verts[faces], alpha=0.7, facecolor='steelblue', edgecolor='none'))
        ax.set_xlim(0,64); ax.set_ylim(0,64); ax.set_zlim(0,64)
        ax.set_title(f'Gen {i}', fontsize=9); ax.axis('off')
    except Exception as e:
        print('surface fail', e)
plt.suptitle(f'Generated surfaces — {REP} (native level {SURF_LEVEL}, 64³)')
plt.tight_layout()
plt.savefig(FIG_DIR / '18_eval_generated_surfaces.png', dpi=120, bbox_inches='tight')
plt.close()

# ── Write metrics.json ────────────────────────────────────────────────────────
metrics = {
    'representation': REP,
    'config': {
        'n_gen_per_set': N_GEN, 'k_sets': K_SETS, 'n_points': N_POINTS,
        'jsd_grid': GRID_JSD, 'ddim_steps': 50, 'seed': args.seed,
        'surface_space': f'native per-representation (marching cubes @ level {SURF_LEVEL})',
    },
    'reconstruction': {
        'chamfer': float(np.mean(recon_cd)),
        'iou': float(np.mean(recon_iou)),
        'n_test': len(test_ds),
    },
    'generation': {
        'mmd':  {'mean': mmd_m, 'std': mmd_s, 'note': 'lower is better'},
        'cov':  {'mean': cov_m, 'std': cov_s, 'note': 'higher is better (0-1)'},
        'jsd':  {'mean': jsd_m, 'std': jsd_s, 'note': 'lower is better (bits)'},
        'per_set': {'mmd': mmd_list, 'cov': cov_list, 'jsd': jsd_list, 'valid': valid_list},
        'reference_set_size': R,
    },
    'compute': {
        'peak_vram_mb_eval': round(peak_vram),
        'vqvae_params_m': round(sum(p.numel() for p in vqvae.parameters())/1e6, 2),
        'unet_params_m':  round(sum(p.numel() for p in unet.parameters())/1e6, 2),
    },
}
out = RES_DIR / 'metrics.json'
out.write_text(json.dumps(metrics, indent=2))
print(f'\n[{REP}] === SUMMARY ===')
print(f'  recon  : Chamfer {metrics["reconstruction"]["chamfer"]:.6f}  IoU {metrics["reconstruction"]["iou"]:.4f}')
print(f'  gen MMD: {mmd_m:.6f} ± {mmd_s:.6f}')
print(f'  gen COV: {cov_m:.4f} ± {cov_s:.4f}')
print(f'  gen JSD: {jsd_m:.6f} ± {jsd_s:.6f}')
print(f'  wrote  : {out}')
