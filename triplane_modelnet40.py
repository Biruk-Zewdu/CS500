"""
Triplane Latent Diffusion — ModelNet40 Chairs (Self-Contained Script)

Triplane ablation variant (Option A: triplane as the DECODER, controlled).
Per the proposal's controlled-ablation rule, the Encoder, VQ bottleneck,
proj/unproj, the 8-channel 4^3 diffusion latent, the DDPM/DDIM and UNet3D, and
the training budget are IDENTICAL to the TSDF/occupancy variants. Only the
decoder changes:

  - Decoder = three 2D feature planes (XY, XZ, YZ) generated from the latent,
    queried at a point (x,y,z) by projecting onto each plane, bilinearly
    sampling, summing, and passing through a small MLP -> scalar field value.
  - Output target = TSDF (continuous, [-1,1]), same as the TSDF baseline, so the
    only thing that differs from TSDF is HOW the latent is decoded into a field.
  - Loss = surface-weighted L1 (identical to the TSDF variant), evaluated on a
    random subset of N_QUERY points per step (standard for implicit decoders).
  - Surface extraction = zero-crossing (level 0.0), as for TSDF.

Stage 2 (diffusion) is byte-for-byte identical to the other variants because it
still models the same 8x4x4x4 latent.

End-to-end: download -> voxelize+TSDF -> train VQ-VAE(triplane) -> extract latents
-> train diffusion -> generate + visualize.
"""

# ── 1. Imports ────────────────────────────────────────────────────────────────
import os, sys, math, time, random, zipfile, shutil
from pathlib import Path
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import Dataset, DataLoader
from scipy.ndimage import distance_transform_edt
from tqdm.auto import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FIG_DIR = Path('results/triplane/figures')
FIG_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')
if device.type == 'cuda':
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')

# ── 2. Download ModelNet40 chairs ─────────────────────────────────────────────
import urllib.request

DATA_ROOT = Path('data_modelnet')
RAW_DIR   = DATA_ROOT / 'raw'
RAW_DIR.mkdir(parents=True, exist_ok=True)

ZIP_PATH = DATA_ROOT / 'ModelNet40.zip'
MN40_URL = 'http://modelnet.cs.princeton.edu/ModelNet40.zip'

if not ZIP_PATH.exists():
    print('Downloading ModelNet40 (~435 MB)...')
    urllib.request.urlretrieve(MN40_URL, ZIP_PATH)
    print('Done.')
else:
    print('Zip already present, skipping download.')

CHAIR_EXTRACT = DATA_ROOT / 'ModelNet40'
if not CHAIR_EXTRACT.exists():
    print('Extracting chair category...')
    with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
        chair_members = [m for m in zf.namelist() if 'ModelNet40/chair/' in m]
        for m in tqdm(chair_members, desc='Extracting'):
            zf.extract(m, DATA_ROOT)
    print('Done.')
else:
    print('Already extracted.')

off_files = sorted((CHAIR_EXTRACT / 'chair').rglob('*.off'))
print(f'Found {len(off_files)} chair .off files')

# ── 3. Preprocessing: voxelize + TSDF (shared with TSDF variant) ──────────────
import trimesh

RES   = 64
TRUNC = 3.0
VOXEL_DIR = DATA_ROOT / 'processed' / 'voxel_64'
TSDF_DIR  = DATA_ROOT / 'processed' / 'tsdf_64'
VOXEL_DIR.mkdir(parents=True, exist_ok=True)
TSDF_DIR.mkdir(parents=True, exist_ok=True)


def voxelize(off_path: Path, resolution: int = 64) -> np.ndarray:
    mesh = trimesh.load(str(off_path), force='mesh')
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    scale = (mesh.bounds[1] - mesh.bounds[0]).max()
    if scale > 0:
        mesh.apply_scale(1.0 / scale)
    vg = mesh.voxelized(pitch=1.0 / resolution).fill()
    dense = vg.matrix.astype(np.uint8)
    out = np.zeros((resolution,) * 3, dtype=np.uint8)
    d = tuple(min(s, resolution) for s in dense.shape)
    out[:d[0], :d[1], :d[2]] = dense[:d[0], :d[1], :d[2]]
    return out


def voxel_to_tsdf(voxel: np.ndarray, truncation: float = 3.0) -> np.ndarray:
    occupied = voxel.astype(bool)
    dist_outside = distance_transform_edt(~occupied).astype(np.float32)
    dist_inside  = distance_transform_edt(occupied).astype(np.float32)
    sdf  = np.where(occupied, -dist_inside, dist_outside)
    tsdf = np.clip(sdf, -truncation, truncation) / truncation
    return tsdf.astype(np.float32)


shape_ids = []
failed    = []
for off_path in tqdm(off_files, desc='Preprocessing 64³'):
    sid = off_path.stem
    voxel_path = VOXEL_DIR / f'{sid}.npy'
    tsdf_path  = TSDF_DIR  / f'{sid}.npy'
    if tsdf_path.exists():
        shape_ids.append(sid)
        continue
    try:
        vox  = voxelize(off_path, RES)
        tsdf = voxel_to_tsdf(vox, TRUNC)
        np.save(str(voxel_path), vox)
        np.save(str(tsdf_path),  tsdf)
        shape_ids.append(sid)
    except Exception as e:
        failed.append((off_path, str(e)))

print(f'Processed: {len(shape_ids)}  Failed: {len(failed)}')
test_arr = np.load(str(TSDF_DIR / f'{shape_ids[0]}.npy'))
assert test_arr.shape == (64, 64, 64)
print(f'Sanity check passed — shape {test_arr.shape}, range [{test_arr.min():.2f}, {test_arr.max():.2f}]')

# ── 4. Train/val/test split (identical seed → identical split) ────────────────
SPLITS_DIR = DATA_ROOT / 'splits'
SPLITS_DIR.mkdir(exist_ok=True)
random.seed(42)
ids = shape_ids.copy()
random.shuffle(ids)
n = len(ids); n_train = int(0.8 * n); n_val = int(0.1 * n)
splits = {'train': ids[:n_train], 'val': ids[n_train:n_train+n_val], 'test': ids[n_train+n_val:]}
for name, sids in splits.items():
    (SPLITS_DIR / f'{name}.txt').write_text('\n'.join(sids) + '\n')
print(f'Split: {len(splits["train"])} train / {len(splits["val"])} val / {len(splits["test"])} test')

# ── 5. Visualize a few TSDF slices ────────────────────────────────────────────
fig, axes = plt.subplots(2, 4, figsize=(12, 6))
for i, ax in enumerate(axes.flat):
    sid  = shape_ids[i]
    tsdf = np.load(str(TSDF_DIR / f'{sid}.npy'))
    ax.imshow(tsdf[:, :, 32], cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_title(sid[:12], fontsize=7); ax.axis('off')
plt.suptitle('TSDF mid-slice (z=32, 64³)', y=1.02)
plt.tight_layout()
plt.savefig(FIG_DIR / '05_tsdf_slices.png', dpi=120, bbox_inches='tight')
plt.close()

# ── 6. Dataset (reads the shared TSDF field) ──────────────────────────────────
class ChairDataset(Dataset):
    def __init__(self, data_root: Path, split: str, augment: bool = False):
        self.tsdf_dir = data_root / 'processed' / 'tsdf_64'
        self.augment  = augment
        ids = (data_root / 'splits' / f'{split}.txt').read_text().splitlines()
        self.shape_ids = [s for s in ids if (self.tsdf_dir / f'{s}.npy').exists()]
    def __len__(self): return len(self.shape_ids)
    def __getitem__(self, idx):
        sid  = self.shape_ids[idx]
        arr  = np.load(str(self.tsdf_dir / f'{sid}.npy')).astype(np.float32)
        if self.augment:
            axes = random.choice([(0,1),(0,2),(1,2)])
            arr  = np.rot90(arr, k=random.randint(1,3), axes=axes).copy()
        return torch.from_numpy(arr).unsqueeze(0), sid

train_ds = ChairDataset(DATA_ROOT, 'train', augment=True)
val_ds   = ChairDataset(DATA_ROOT, 'val',   augment=False)
x, sid = train_ds[0]
assert x.shape == (1, 64, 64, 64)
print(f'Dataset OK — shape {tuple(x.shape)}, range [{x.min():.2f}, {x.max():.2f}]')

# ── 7. Models ─────────────────────────────────────────────────────────────────
# Encoder + VQ + proj/unproj are IDENTICAL to the TSDF/occupancy variants.
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(min(32, out_ch), out_ch), nn.SiLU(inplace=True))
    def forward(self, x): return self.block(x)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            ConvBlock(1,32,1), ConvBlock(32,64,2), ConvBlock(64,128,2),
            ConvBlock(128,256,2), ConvBlock(256,256,2))
    def forward(self, x): return self.net(x)

@dataclass
class VQOut:
    z_q: torch.Tensor
    commit_loss: torch.Tensor
    codebook_loss: torch.Tensor
    indices: torch.Tensor
    usage: float

class VQBottleneck(nn.Module):
    def __init__(self, K=128, D=256, decay=0.99, eps=1e-5):
        super().__init__()
        self.K, self.D, self.decay, self.eps = K, D, decay, eps
        emb = F.normalize(torch.randn(K, D), dim=1)
        self.register_buffer('embedding', emb)
        self.register_buffer('cluster_size', torch.ones(K))
        self.register_buffer('embed_avg', emb.clone())
    def forward(self, z_e):
        B, D, H, W, L = z_e.shape
        flat = z_e.permute(0,2,3,4,1).contiguous().view(-1, D).float()
        dists = (flat.pow(2).sum(1, keepdim=True) - 2*flat @ self.embedding.t() + self.embedding.pow(2).sum(1))
        idx = dists.argmin(1)
        z_q_flat = self.embedding[idx]
        if self.training:
            with torch.no_grad():
                one_hot = F.one_hot(idx, self.K).float()
                self.cluster_size.mul_(self.decay).add_(one_hot.sum(0), alpha=1-self.decay)
                self.embed_avg.mul_(self.decay).add_(one_hot.t() @ flat, alpha=1-self.decay)
                n = self.cluster_size.sum()
                smoothed = (self.cluster_size + self.eps) / (n + self.K*self.eps) * n
                self.embedding.copy_(self.embed_avg / smoothed.unsqueeze(1))
                dead = self.cluster_size < 0.5
                if dead.any():
                    nd = int(dead.sum().item())
                    ri = torch.randint(0, flat.shape[0], (nd,), device=flat.device)
                    self.embedding[dead] = flat[ri].detach()
                    self.cluster_size[dead] = 1.0
                    self.embed_avg[dead] = flat[ri].detach()
        commit_loss = F.mse_loss(z_q_flat.detach(), flat)
        codebook_loss = torch.tensor(0.0, device=flat.device)
        z_q_flat_st = flat + (z_q_flat - flat).detach()
        z_q = z_q_flat_st.view(B,H,W,L,D).permute(0,4,1,2,3).contiguous()
        return VQOut(z_q, commit_loss, codebook_loss, idx, idx.unique().numel()/self.K)

# --- Triplane decoder ---
class UpBlock2D(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1, bias=False),
            nn.GroupNorm(min(32, out_ch), out_ch), nn.SiLU(inplace=True))
    def forward(self, x): return self.block(x)

class PlaneGen(nn.Module):
    """(B,256,4,4) -> (B,C_plane,64,64) via four 2D up-blocks."""
    def __init__(self, in_ch=256, c_plane=32):
        super().__init__()
        self.net = nn.Sequential(
            UpBlock2D(in_ch,128), UpBlock2D(128,64), UpBlock2D(64,32), UpBlock2D(32,32),
            nn.Conv2d(32, c_plane, 3, padding=1))
    def forward(self, x): return self.net(x)

class TriplaneDecoder(nn.Module):
    """
    latent (256,4^3) -> 3 axis-aligned feature planes (XY, XZ, YZ) at 64x64,
    queried at point (x,y,z) by bilinear sampling each plane + summation + MLP.
    Output activation Tanh => TSDF target in [-1,1].
    """
    def __init__(self, c_plane=32, res=64):
        super().__init__()
        self.res = res
        self.gen_xy = PlaneGen(256, c_plane)
        self.gen_xz = PlaneGen(256, c_plane)
        self.gen_yz = PlaneGen(256, c_plane)
        self.mlp = nn.Sequential(
            nn.Linear(c_plane, 64), nn.SiLU(),
            nn.Linear(64, 64), nn.SiLU(),
            nn.Linear(64, 1))
        self._full = None   # cached full-grid coords

    def make_planes(self, z_d):
        # z_d: (B,256,X,Y,Z); collapse one axis per plane
        xy = z_d.mean(dim=4)   # -> (B,256,X,Y)
        xz = z_d.mean(dim=3)   # -> (B,256,X,Z)
        yz = z_d.mean(dim=2)   # -> (B,256,Y,Z)
        return self.gen_xy(xy), self.gen_xz(xz), self.gen_yz(yz)

    @staticmethod
    def _sample(plane, ca, cb):
        # plane (B,C,Ha,Wb); sample at a=ca (height H), b=cb (width W)
        B, N = ca.shape
        grid = torch.stack([cb, ca], dim=-1).view(B, N, 1, 2)  # [...,0]=W, [...,1]=H
        out = F.grid_sample(plane, grid, mode='bilinear', align_corners=True)  # (B,C,N,1)
        return out.squeeze(-1)  # (B,C,N)

    def query(self, planes, coords):
        # coords: (B,N,3) in [-1,1], columns (cx,cy,cz)
        p_xy, p_xz, p_yz = planes
        cx, cy, cz = coords[...,0], coords[...,1], coords[...,2]
        f = self._sample(p_xy, cx, cy) + self._sample(p_xz, cx, cz) + self._sample(p_yz, cy, cz)
        f = f.permute(0, 2, 1)            # (B,N,C)
        return torch.tanh(self.mlp(f)).squeeze(-1)   # (B,N)

    def forward(self, z_d, coords):
        return self.query(self.make_planes(z_d), coords)

    def full_coords(self, device):
        if self._full is None or self._full.device != device:
            r = self.res
            lin = torch.linspace(-1, 1, r, device=device)
            gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing='ij')
            self._full = torch.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)], dim=-1)
        return self._full   # (r^3, 3)

    @torch.no_grad()
    def decode_full(self, z_d, chunk=32768):
        planes = self.make_planes(z_d)
        B = z_d.shape[0]
        coords = self.full_coords(z_d.device)
        N = coords.shape[0]
        cc = coords.unsqueeze(0).expand(B, -1, -1)
        out = torch.empty(B, N, device=z_d.device)
        for s in range(0, N, chunk):
            out[:, s:s+chunk] = self.query(planes, cc[:, s:s+chunk])
        return out.view(B, 1, self.res, self.res, self.res)

class VQVAE(nn.Module):
    def __init__(self, K=128, latent_ch=8, c_plane=32):
        super().__init__()
        self.encoder = Encoder()
        self.vq      = VQBottleneck(K=K)
        self.proj    = nn.Conv3d(256, latent_ch, 1)
        self.unproj  = nn.Conv3d(latent_ch, 256, 1)
        self.decoder = TriplaneDecoder(c_plane=c_plane)
    def forward(self, x, coords):
        z_e = self.encoder(x)
        vqo = self.vq(z_e)
        z_c = self.proj(vqo.z_q)
        z_d = self.unproj(z_c)
        pred = self.decoder(z_d, coords)   # (B,N) queried field values
        return pred, vqo, z_c
    @torch.no_grad()
    def encode(self, x):
        return self.proj(self.vq(self.encoder(x)).z_q)   # (B,8,4,4,4)
    @torch.no_grad()
    def decode(self, z_c):
        return self.decoder.decode_full(self.unproj(z_c))   # (B,1,64,64,64)

# Sanity check
with torch.no_grad():
    dummy  = torch.randn(2, 1, 64, 64, 64)
    m      = VQVAE()
    coords = m.decoder.full_coords(torch.device('cpu'))[:1000].unsqueeze(0).expand(2, -1, -1)
    pred, vqo, z_c = m(dummy, coords)
    assert pred.shape == (2, 1000), f'Bad query shape: {pred.shape}'
    assert z_c.shape  == (2, 8, 4, 4, 4)
    full = m.decode(z_c)
    assert full.shape == (2, 1, 64, 64, 64)
print('VQ-VAE (triplane) sanity check passed')
print(f'  Latent : {tuple(z_c.shape)}  ← 8-ch for diffusion (shared)')
print(f'  Decode : {tuple(full.shape)}')
print(f'  Params : {sum(p.numel() for p in m.parameters())/1e6:.1f}M')

# ── 8. Train VQ-VAE ───────────────────────────────────────────────────────────
CFG = SimpleNamespace(
    batch_size      = 16,
    num_steps       = 100000,
    lr              = 1e-4,
    warmup_steps    = 1000,
    mixed_precision = (device.type == 'cuda'),
    commit_weight   = 0.25,
    n_query         = 8192,                       # points queried per step
    log_every       = 200,
    ckpt_dir        = Path('results/triplane/checkpoints/vqvae'),
)
CFG.ckpt_dir.mkdir(parents=True, exist_ok=True)

train_loader = DataLoader(train_ds, batch_size=CFG.batch_size, shuffle=True,
                          num_workers=4, pin_memory=True, drop_last=True)
val_loader   = DataLoader(val_ds, batch_size=CFG.batch_size, shuffle=False,
                          num_workers=4, pin_memory=True)

vqvae     = VQVAE().to(device)
optimizer = torch.optim.AdamW(vqvae.parameters(), lr=CFG.lr)
scaler    = GradScaler(enabled=CFG.mixed_precision)
full_coords = vqvae.decoder.full_coords(device)   # (64^3,3)
FLAT = RES ** 3

def lr_lambda(step):
    if step < CFG.warmup_steps: return step / max(1, CFG.warmup_steps)
    p = (step - CFG.warmup_steps) / max(1, CFG.num_steps - CFG.warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * p))
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

loss_history = {'step': [], 'recon': [], 'commit': [], 'usage': []}
data_iter = iter(train_loader)
global_step = 0

vqvae.train()
with tqdm(total=CFG.num_steps, desc='VQ-VAE 64³ (triplane)') as pbar:
    while global_step < CFG.num_steps:
        try: x, _ = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader); x, _ = next(data_iter)
        x = x.to(device, non_blocking=True)               # (B,1,64,64,64)
        B = x.shape[0]
        qidx = torch.randint(0, FLAT, (CFG.n_query,), device=device)
        coords = full_coords[qidx].unsqueeze(0).expand(B, -1, -1)   # (B,Nq,3)
        gt = x.view(B, -1)[:, qidx]                       # (B,Nq) GT TSDF at queries

        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=CFG.mixed_precision):
            pred, vqo, _ = vqvae(x, coords)               # (B,Nq)
            surface_mask = (gt.abs() < 0.3).float()
            weight       = 1.0 + 9.0 * surface_mask
            l_recon      = (F.l1_loss(pred, gt, reduction='none') * weight).mean()
            l_total      = l_recon + CFG.commit_weight * vqo.commit_loss

        scaler.scale(l_total).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(vqvae.parameters(), 1.0)
        scaler.step(optimizer); scaler.update(); scheduler.step()
        global_step += 1; pbar.update(1)

        if global_step % CFG.log_every == 0:
            loss_history['step'].append(global_step)
            loss_history['recon'].append(l_recon.item())
            loss_history['commit'].append(vqo.commit_loss.item())
            loss_history['usage'].append(vqo.usage * 100)
            vram = torch.cuda.max_memory_allocated(device)/1e6 if device.type=='cuda' else 0
            pbar.set_postfix(recon=f'{l_recon.item():.4f}', usage=f'{vqo.usage*100:.0f}%', vram=f'{vram:.0f}MB')

torch.save(vqvae.state_dict(), str(CFG.ckpt_dir / 'vqvae_final.pt'))
print('VQ-VAE (triplane) training complete.')
if device.type == 'cuda':
    print(f'Peak VRAM: {torch.cuda.max_memory_allocated(device)/1e6:.0f} MB')

# ── 9. Plot VQ-VAE training curves ───────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
axes[0].plot(loss_history['step'], loss_history['recon']); axes[0].set_title('Reconstruction Loss (surface-weighted L1)'); axes[0].set_xlabel('Step')
axes[1].plot(loss_history['step'], loss_history['commit'], color='orange', label='commit'); axes[1].set_title('Commitment Loss'); axes[1].set_xlabel('Step'); axes[1].legend()
axes[2].plot(loss_history['step'], loss_history['usage'], color='green'); axes[2].set_title('Codebook Usage %'); axes[2].set_xlabel('Step'); axes[2].set_ylim(0,100); axes[2].axhline(60, color='red', linestyle='--', alpha=0.5, label='60% target'); axes[2].legend()
for ax in axes: ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig(FIG_DIR / '09_vqvae_curves.png', dpi=120, bbox_inches='tight'); plt.close()

# ── 10. Visualize reconstructions ─────────────────────────────────────────────
vqvae.eval()
fig, axes = plt.subplots(4, 4, figsize=(12, 12))
with torch.no_grad():
    for i in range(4):
        x, sid = val_ds[i]
        x_in = x.unsqueeze(0).to(device)
        with autocast(enabled=CFG.mixed_precision):
            recon = vqvae.decode(vqvae.encode(x_in))     # (1,1,64,64,64)
        orig = x[0, :, :, 32].numpy()
        rec  = recon[0, 0, :, :, 32].cpu().float().numpy()
        axes[i][0].imshow(orig, cmap='RdBu_r', vmin=-1, vmax=1); axes[i][0].set_title(f'GT {i}', fontsize=8)
        axes[i][1].imshow(rec,  cmap='RdBu_r', vmin=-1, vmax=1); axes[i][1].set_title(f'Recon {i}', fontsize=8)
        axes[i][2].imshow(np.abs(orig-rec), cmap='hot', vmin=0, vmax=0.5); axes[i][2].set_title('|diff|', fontsize=8)
        axes[i][3].imshow((orig <= 0).astype(float), cmap='gray'); axes[i][3].set_title('GT surface', fontsize=8)
for ax in axes.flat: ax.axis('off')
plt.suptitle('Triplane Reconstructions — mid-slice z=32 (64³)', y=1.01)
plt.tight_layout(); plt.savefig(FIG_DIR / '10_vqvae_recon.png', dpi=120, bbox_inches='tight'); plt.close()

# ── 11. Extract latents for diffusion (identical mechanism) ───────────────────
LATENT_DIR = DATA_ROOT / 'latents' / 'triplane_64'
LATENT_DIR.mkdir(parents=True, exist_ok=True)
vqvae.eval()
all_ds = ChairDataset(DATA_ROOT, 'train', augment=False)
all_loader = DataLoader(all_ds, batch_size=16, shuffle=False, num_workers=4)
with torch.no_grad():
    for x_batch, sids in tqdm(all_loader, desc='Extracting latents'):
        x_batch = x_batch.to(device)
        with autocast(enabled=CFG.mixed_precision):
            z_c = vqvae.encode(x_batch)
        for i, sid in enumerate(sids):
            np.save(str(LATENT_DIR / f'{sid}.npy'), z_c[i].cpu().float().numpy())
latent_files = list(LATENT_DIR.glob('*.npy'))
example = np.load(str(latent_files[0]))
print(f'Saved {len(latent_files)} latents  shape: {example.shape}')
all_lats_np = np.stack([np.load(str(f)) for f in sorted(LATENT_DIR.glob('*.npy'))])
LAT_MEAN = float(all_lats_np.mean()); LAT_STD = float(all_lats_np.std())
np.save(str(CFG.ckpt_dir / 'lat_mean.npy'), np.array(LAT_MEAN))
np.save(str(CFG.ckpt_dir / 'lat_std.npy'),  np.array(LAT_STD))
print(f'Latent stats: mean={LAT_MEAN:.4f}, std={LAT_STD:.4f}')

# ── 12. Diffusion models (IDENTICAL to other variants) ────────────────────────
class DDPM(nn.Module):
    def __init__(self, T=1000, beta_start=1e-4, beta_end=0.02):
        super().__init__()
        betas = torch.linspace(beta_start, beta_end, T)
        a_bar = torch.cumprod(1.0 - betas, 0)
        self.T = T
        self.register_buffer('betas', betas); self.register_buffer('a_bar', a_bar)
        self.register_buffer('sqrt_a', a_bar.sqrt()); self.register_buffer('sqrt_1a', (1-a_bar).sqrt())
    def q_sample(self, x0, t, noise=None):
        if noise is None: noise = torch.randn_like(x0)
        def c(buf): return buf[t].view(-1, *([1]*(x0.ndim-1)))
        return c(self.sqrt_a)*x0 + c(self.sqrt_1a)*noise, noise
    def p_loss(self, model, x0):
        t = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)
        xt, e = self.q_sample(x0, t)
        return F.mse_loss(model(xt, t), e)

class TimeEmb(nn.Module):
    def __init__(self, dim):
        super().__init__(); self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim*4), nn.SiLU(), nn.Linear(dim*4, dim*4))
    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000)*torch.arange(half, device=t.device, dtype=torch.float32)/half)
        a = t[:,None].float()*freqs[None]
        return self.mlp(torch.cat([a.sin(), a.cos()], -1))

class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, tdim):
        super().__init__()
        self.n1 = nn.GroupNorm(min(32,in_ch), in_ch); self.c1 = nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False)
        self.n2 = nn.GroupNorm(min(32,out_ch), out_ch); self.c2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.act = nn.SiLU(); self.tproj = nn.Linear(tdim, out_ch*2)
        self.skip = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()
    def forward(self, x, te):
        h = self.c1(self.act(self.n1(x)))
        sc, sh = self.tproj(self.act(te)).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).chunk(2, 1)
        h = self.act(self.n2(h)*(1+sc)+sh)
        return self.c2(h) + self.skip(x)

class UNet3D(nn.Module):
    def __init__(self, in_ch=8, base=64):
        super().__init__(); tdim = base*4
        self.temb = TimeEmb(base)
        self.d0 = ResBlock(in_ch, base, tdim); self.d1 = ResBlock(base, base*2, tdim)
        self.b0 = ResBlock(base*2, base*4, tdim); self.b1 = ResBlock(base*4, base*2, tdim)
        self.u1 = ResBlock(base*4, base*2, tdim); self.u0 = ResBlock(base*3, base, tdim)
        self.out = nn.Sequential(nn.GroupNorm(min(32,base), base), nn.SiLU(), nn.Conv3d(base, in_ch, 1))
    def forward(self, x, t):
        te = self.temb(t)
        h0 = self.d0(x, te); h1 = self.d1(h0, te)
        h = self.b0(h1, te); h = self.b1(h, te)
        h = self.u1(torch.cat([h, h1], 1), te); h = self.u0(torch.cat([h, h0], 1), te)
        return self.out(h)

with torch.no_grad():
    lat = torch.randn(4, 8, 4, 4, 4); un = UNet3D(in_ch=8)
    pred = un(lat, torch.tensor([500,100,200,999]))
    assert pred.shape == lat.shape
print(f'UNet3D sanity check passed — {tuple(pred.shape)}; params {sum(p.numel() for p in un.parameters())/1e6:.2f}M')

# ── 13. Train diffusion ───────────────────────────────────────────────────────
from torch.utils.data import TensorDataset as TDS
DIFF_CFG = SimpleNamespace(
    num_steps=100000, lr=2e-4, log_every=200,
    ckpt_dir=Path('results/triplane/checkpoints/diffusion'),
    mixed_precision=(device.type == 'cuda'))
DIFF_CFG.ckpt_dir.mkdir(parents=True, exist_ok=True)
LAT_MEAN = float(np.load(str(CFG.ckpt_dir / 'lat_mean.npy')))
LAT_STD  = float(np.load(str(CFG.ckpt_dir / 'lat_std.npy')))
print(f'Latent stats — mean: {LAT_MEAN:.4f}, std: {LAT_STD:.4f}')
all_lats = np.stack([np.load(str(f)) for f in sorted(LATENT_DIR.glob('*.npy'))])
all_lats_norm = (all_lats - LAT_MEAN) / (LAT_STD + 1e-8)
print(f'Normalized latents — mean: {all_lats_norm.mean():.4f}, std: {all_lats_norm.std():.4f}  shape {all_lats_norm.shape}')
lat_ds = TDS(torch.from_numpy(all_lats_norm).float())
lat_loader = DataLoader(lat_ds, batch_size=16, shuffle=True, num_workers=2, drop_last=True)

ddpm = DDPM(T=1000).to(device); unet = UNet3D(in_ch=8).to(device)
opt_d = torch.optim.AdamW(unet.parameters(), lr=DIFF_CFG.lr)
scaler_d = GradScaler(enabled=DIFF_CFG.mixed_precision)
diff_losses = []; data_iter_d = iter(lat_loader); diff_step = 0
unet.train()
with tqdm(total=DIFF_CFG.num_steps, desc='Diffusion 8-ch (triplane)') as pbar:
    while diff_step < DIFF_CFG.num_steps:
        try: (x0,) = next(data_iter_d)
        except StopIteration:
            data_iter_d = iter(lat_loader); (x0,) = next(data_iter_d)
        x0 = x0.to(device, non_blocking=True)
        opt_d.zero_grad(set_to_none=True)
        with autocast(enabled=DIFF_CFG.mixed_precision):
            loss = ddpm.p_loss(unet, x0)
        scaler_d.scale(loss).backward(); scaler_d.unscale_(opt_d)
        torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
        scaler_d.step(opt_d); scaler_d.update(); diff_step += 1; pbar.update(1)
        if diff_step % DIFF_CFG.log_every == 0:
            diff_losses.append(loss.item()); pbar.set_postfix(loss=f'{loss.item():.5f}')
torch.save({'unet': unet.state_dict(), 'step': diff_step}, str(DIFF_CFG.ckpt_dir / 'unet_final.pt'))
print('Diffusion (triplane) training complete.')
plt.figure(figsize=(8,3)); plt.plot(range(DIFF_CFG.log_every, DIFF_CFG.num_steps+1, DIFF_CFG.log_every), diff_losses)
plt.title('Diffusion Loss (MSE on normalized 8-ch latents)'); plt.xlabel('Step'); plt.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig(FIG_DIR / '13_diffusion_loss.png', dpi=120, bbox_inches='tight'); plt.close()

# ── 14. DDIM Sampler ──────────────────────────────────────────────────────────
class DDIMSampler:
    def __init__(self, ddpm, steps=50):
        self.ddpm = ddpm; self.steps = steps
        step = ddpm.T // steps
        self.ts = list(range(ddpm.T-1, -1, -step))[:steps]
    @torch.no_grad()
    def sample(self, model, shape, device, eta=0.0):
        abar = self.ddpm.a_bar; x = torch.randn(shape, device=device)
        for i, t_cur in enumerate(self.ts):
            t_prv = self.ts[i+1] if i+1 < len(self.ts) else -1
            at = abar[t_cur]; ap = abar[t_prv] if t_prv >= 0 else torch.ones(1, device=device)
            tb = torch.full((shape[0],), t_cur, device=device, dtype=torch.long)
            eps = model(x, tb)
            x0p = ((x - (1-at).sqrt()*eps)/at.sqrt()).clamp(-1,1)
            sigma = eta*((1-ap)/(1-at)).sqrt()*(1-at/ap).sqrt()
            x = ap.sqrt()*x0p + (1-ap-sigma**2).sqrt()*eps + sigma*torch.randn_like(x)
        return x
sampler = DDIMSampler(ddpm, steps=50)
print('DDIM sampler ready.')

# ── 15. Generate + visualize ──────────────────────────────────────────────────
unet.eval(); vqvae.eval()
N_GEN = 8
print(f'Sampling {N_GEN} shapes via DDIM (50 steps)...')
t0 = time.time()
z_gen = sampler.sample(unet, (N_GEN, 8, 4, 4, 4), device)
z_gen = z_gen * LAT_STD + LAT_MEAN
with torch.no_grad():
    with autocast(enabled=CFG.mixed_precision):
        tsdf_gen = vqvae.decode(z_gen)
print(f'Inference time : {(time.time()-t0)/N_GEN:.2f}s per shape')
print(f'TSDF range     : [{tsdf_gen.min():.3f}, {tsdf_gen.max():.3f}]')
fig, axes = plt.subplots(2, N_GEN//2, figsize=(16,5))
for i, ax in enumerate(axes.flat):
    tsdf = tsdf_gen[i, 0].cpu().float().numpy()
    ax.imshow(tsdf[:, :, 32], cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_title(f'Gen {i}', fontsize=8); ax.axis('off')
plt.suptitle('Generated chairs — Triplane TSDF mid-slice (z=32, 64³)')
plt.tight_layout(); plt.savefig(FIG_DIR / '15_generated_slices.png', dpi=120, bbox_inches='tight'); plt.close()

# ── 16. Quick evaluation (Stage 1) ────────────────────────────────────────────
from skimage.measure import marching_cubes
def tsdf_to_pc(tsdf, n=2048):
    try:
        verts, _, _, _ = marching_cubes(tsdf, level=0.0)
        verts = verts / np.array(tsdf.shape)
        if len(verts) == 0: return None
        idx = np.random.choice(len(verts), n, replace=(len(verts) < n))
        return verts[idx].astype(np.float32)
    except Exception:
        return None
def chamfer(p1, p2):
    a = torch.from_numpy(p1).float(); b = torch.from_numpy(p2).float()
    d = torch.cdist(a, b)
    return (d.min(1).values.mean() + d.min(0).values.mean()).item()
def iou(pred_tsdf, gt_vox):
    p = (pred_tsdf <= 0).astype(float); g = (gt_vox > 0).astype(float)
    return (p*g).sum() / ((p+g) > 0).sum()
vqvae.eval()
test_ds = ChairDataset(DATA_ROOT, 'test', augment=False)
chds, ious = [], []
for i in tqdm(range(len(test_ds)), desc='Eval'):
    x, sid = test_ds[i]
    x_in = x.unsqueeze(0).to(device)
    with torch.no_grad(), autocast(enabled=CFG.mixed_precision):
        recon = vqvae.decode(vqvae.encode(x_in))
    pred = recon[0, 0].cpu().float().numpy(); gt = x[0].numpy()
    pp, gp = tsdf_to_pc(pred), tsdf_to_pc(gt)
    if pp is not None and gp is not None: chds.append(chamfer(pp, gp))
    vox_path = DATA_ROOT / 'processed' / 'voxel_64' / f'{sid}.npy'
    if vox_path.exists(): ious.append(iou(pred, np.load(str(vox_path))))
print(f'\n=== Stage 1 Results — TRIPLANE ({len(test_ds)} test shapes) ===')
print(f'Chamfer Distance : {np.mean(chds):.6f}  (n={len(chds)})')
print(f'IoU              : {np.mean(ious):.4f}  (n={len(ious)})')
if device.type == 'cuda':
    print(f'Peak VRAM        : {torch.cuda.max_memory_allocated(device)/1e6:.0f} MB')

# ── 17. 3D surface visualization ──────────────────────────────────────────────
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
fig = plt.figure(figsize=(16, 4))
for i in range(4):
    tsdf = tsdf_gen[i, 0].cpu().float().numpy()
    try:
        verts, faces, _, _ = marching_cubes(tsdf, level=0.0)
        ax = fig.add_subplot(1, 4, i+1, projection='3d')
        ax.add_collection3d(Poly3DCollection(verts[faces], alpha=0.7, facecolor='steelblue', edgecolor='none'))
        ax.set_xlim(0,64); ax.set_ylim(0,64); ax.set_zlim(0,64)
        ax.set_title(f'Generated {i}', fontsize=9); ax.axis('off')
    except Exception as e:
        print(f'Shape {i}: no surface — {e}')
plt.suptitle('Generated Chair Surfaces — Triplane (64³)')
plt.tight_layout(); plt.savefig(FIG_DIR / '17_generated_surfaces.png', dpi=120, bbox_inches='tight'); plt.close()

print('\nAll figures saved to:', FIG_DIR.resolve())
print('Done.')
