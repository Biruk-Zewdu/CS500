"""
Occupancy Latent Diffusion — ModelNet40 Chairs (Self-Contained Script)

Occupancy ablation variant of tsdf_modelnet40.py. Per the project proposal,
the Encoder, VQ bottleneck, proj/unproj, UNet3D, DDPM and DDIM are IDENTICAL
to the TSDF variant. Only the representation-specific parts change:

  - Data: encoder sees the binary occupancy grid (voxel_64), not the TSDF.
  - Decoder head: raw logits (no Tanh).
  - Reconstruction loss: binary cross-entropy (BCEWithLogits), not surface-weighted L1.
  - Eval / viz: marching-cubes at level=0.5, IoU threshold at 0.5, sigmoid on logits.
  - Checkpoint / latent dirs: occ_64 (so it does not clobber the TSDF run).

End-to-end pipeline:
1. Download ModelNet40 chairs
2. Voxelize (occupancy grid)
3. Train VQ-VAE
4. Extract latents
5. Train diffusion
6. Generate + visualize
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

FIG_DIR = Path('results/occupancy/figures')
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

# Extract only the chair category to save space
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

# ── 3. Preprocessing: voxelize (occupancy) ────────────────────────────────────
import trimesh

RES   = 64     # ↑ from 32 — higher resolution, same data
VOXEL_DIR = DATA_ROOT / 'processed' / 'voxel_64'
VOXEL_DIR.mkdir(parents=True, exist_ok=True)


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


shape_ids = []
failed    = []

for off_path in tqdm(off_files, desc='Preprocessing 64³ (occupancy)'):
    sid = off_path.stem
    voxel_path = VOXEL_DIR / f'{sid}.npy'

    if voxel_path.exists():
        shape_ids.append(sid)
        continue
    try:
        vox = voxelize(off_path, RES)
        np.save(str(voxel_path), vox)
        shape_ids.append(sid)
    except Exception as e:
        failed.append((off_path, str(e)))

print(f'Processed: {len(shape_ids)}  Failed: {len(failed)}')

test_arr = np.load(str(VOXEL_DIR / f'{shape_ids[0]}.npy'))
assert test_arr.shape == (64, 64, 64), f'Bad shape: {test_arr.shape}'
assert set(np.unique(test_arr)).issubset({0, 1}), 'Occupancy must be binary'
print(f'Sanity check passed — shape {test_arr.shape}, '
      f'occupied fraction {test_arr.mean():.4f}')

# ── 4. Train/val/test split ────────────────────────────────────────────────────
SPLITS_DIR = DATA_ROOT / 'splits'
SPLITS_DIR.mkdir(exist_ok=True)

random.seed(42)
ids = shape_ids.copy()
random.shuffle(ids)
n = len(ids)
n_train = int(0.8 * n)
n_val   = int(0.1 * n)

splits = {
    'train': ids[:n_train],
    'val':   ids[n_train:n_train + n_val],
    'test':  ids[n_train + n_val:],
}
for name, sids in splits.items():
    (SPLITS_DIR / f'{name}.txt').write_text('\n'.join(sids) + '\n')

print(f'Split: {len(splits["train"])} train / {len(splits["val"])} val / {len(splits["test"])} test')

# ── 5. Visualize a few occupancy slices ───────────────────────────────────────
fig, axes = plt.subplots(2, 4, figsize=(12, 6))
for i, ax in enumerate(axes.flat):
    sid  = shape_ids[i]
    occ  = np.load(str(VOXEL_DIR / f'{sid}.npy')).astype(np.float32)
    ax.imshow(occ[:, :, 32], cmap='gray', vmin=0, vmax=1)  # z=32 mid-slice for 64³
    ax.set_title(sid[:12], fontsize=7)
    ax.axis('off')
plt.suptitle('Occupancy mid-slice (z=32, 64³)', y=1.02)
plt.tight_layout()
plt.savefig(FIG_DIR / '05_occ_slices.png', dpi=120, bbox_inches='tight')
plt.close()

# ── 6. Dataset ────────────────────────────────────────────────────────────────
class ChairDataset(Dataset):
    def __init__(self, data_root: Path, split: str, augment: bool = False):
        self.voxel_dir = data_root / 'processed' / 'voxel_64'
        self.augment   = augment
        ids = (data_root / 'splits' / f'{split}.txt').read_text().splitlines()
        self.shape_ids = [s for s in ids if (self.voxel_dir / f'{s}.npy').exists()]

    def __len__(self): return len(self.shape_ids)

    def __getitem__(self, idx):
        sid  = self.shape_ids[idx]
        arr  = np.load(str(self.voxel_dir / f'{sid}.npy')).astype(np.float32)  # {0,1}
        if self.augment:
            axes = random.choice([(0,1),(0,2),(1,2)])
            arr  = np.rot90(arr, k=random.randint(1,3), axes=axes).copy()
        return torch.from_numpy(arr).unsqueeze(0), sid  # (1, 64, 64, 64)


train_ds = ChairDataset(DATA_ROOT, 'train', augment=True)
val_ds   = ChairDataset(DATA_ROOT, 'val',   augment=False)

x, sid = train_ds[0]
assert x.shape == (1, 64, 64, 64), f'Expected (1,64,64,64), got {x.shape}'
assert x.min() >= 0.0 and x.max() <= 1.0
print(f'Dataset OK — shape {tuple(x.shape)}, range [{x.min():.2f}, {x.max():.2f}]')

# ── 7. Models ─────────────────────────────────────────────────────────────────

# --- Encoder (4 strided blocks: 64³ → 32³ → 16³ → 8³ → 4³) ---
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
            ConvBlock(1,   32,  stride=1),  # (B,  32, 64, 64, 64)
            ConvBlock(32,  64,  stride=2),  # (B,  64, 32, 32, 32)
            ConvBlock(64,  128, stride=2),  # (B, 128, 16, 16, 16)
            ConvBlock(128, 256, stride=2),  # (B, 256,  8,  8,  8)
            ConvBlock(256, 256, stride=2),  # (B, 256,  4,  4,  4)
        )
    def forward(self, x): return self.net(x)


# --- VQ Bottleneck (EMA + random restart) ---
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
        self.register_buffer('embedding',    emb)
        self.register_buffer('cluster_size', torch.ones(K))
        self.register_buffer('embed_avg',    emb.clone())

    def forward(self, z_e):
        B, D, H, W, L = z_e.shape
        flat = z_e.permute(0,2,3,4,1).contiguous().view(-1, D).float()
        dists = (
            flat.pow(2).sum(1, keepdim=True)
            - 2 * flat @ self.embedding.t()
            + self.embedding.pow(2).sum(1)
        )
        idx      = dists.argmin(1)
        z_q_flat = self.embedding[idx]
        if self.training:
            with torch.no_grad():
                one_hot = F.one_hot(idx, self.K).float()
                self.cluster_size.mul_(self.decay).add_(one_hot.sum(0), alpha=1-self.decay)
                self.embed_avg.mul_(self.decay).add_(one_hot.t() @ flat, alpha=1-self.decay)
                n        = self.cluster_size.sum()
                smoothed = (self.cluster_size + self.eps) / (n + self.K * self.eps) * n
                self.embedding.copy_(self.embed_avg / smoothed.unsqueeze(1))
                dead = self.cluster_size < 0.5
                if dead.any():
                    n_dead   = int(dead.sum().item())
                    rand_idx = torch.randint(0, flat.shape[0], (n_dead,), device=flat.device)
                    self.embedding[dead]    = flat[rand_idx].detach()
                    self.cluster_size[dead] = 1.0
                    self.embed_avg[dead]    = flat[rand_idx].detach()
        commit_loss   = F.mse_loss(z_q_flat.detach(), flat)
        codebook_loss = torch.tensor(0.0, device=flat.device)
        z_q_flat_st   = flat + (z_q_flat - flat).detach()
        z_q = z_q_flat_st.view(B,H,W,L,D).permute(0,4,1,2,3).contiguous()
        return VQOut(z_q, commit_loss, codebook_loss, idx, idx.unique().numel()/self.K)


# --- Occupancy Decoder (4 up-blocks: 4³ → 8³ → 16³ → 32³ → 64³) ---
class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose3d(in_ch, out_ch, 4, stride=2, padding=1, bias=False),
            nn.GroupNorm(min(32, out_ch), out_ch),
            nn.SiLU(inplace=True),
        )
    def forward(self, x): return self.block(x)


class OccupancyDecoder(nn.Module):
    """
    Identical to the TSDF decoder body, but the head emits a single raw LOGIT
    per voxel (no Tanh). Apply sigmoid downstream to get occupancy probability.
    """
    def __init__(self):
        super().__init__()
        self.up0 = UpBlock(256, 256)   #  4³ →  8³
        self.up1 = UpBlock(256, 128)   #  8³ → 16³
        self.up2 = UpBlock(128, 64)    # 16³ → 32³
        self.up3 = UpBlock(64,  32)    # 32³ → 64³
        self.head = nn.Conv3d(32, 1, 3, padding=1)   # raw logits, no activation
    def forward(self, z_q):
        return self.head(self.up3(self.up2(self.up1(self.up0(z_q)))))


# --- VQ-VAE with latent projection 256→8 ---
class VQVAE(nn.Module):
    """
    Full pipeline: Encoder → VQ → proj(256→8) → unproj(8→256) → Decoder
    The proj/unproj layer compresses latents so diffusion models 512 numbers
    instead of 16,384 — dramatically easier to learn from 711 shapes.
    """
    def __init__(self, K=128, latent_ch=8):
        super().__init__()
        self.encoder  = Encoder()
        self.vq       = VQBottleneck(K=K)
        self.proj     = nn.Conv3d(256, latent_ch, 1)   # 1×1×1 conv: 256 → 8
        self.unproj   = nn.Conv3d(latent_ch, 256, 1)   # 1×1×1 conv:   8 → 256
        self.decoder  = OccupancyDecoder()

    def forward(self, x):
        z_e   = self.encoder(x)           # (B, 256,  4, 4, 4)
        vqo   = self.vq(z_e)              # (B, 256,  4, 4, 4) quantized
        z_c   = self.proj(vqo.z_q)        # (B,   8,  4, 4, 4) compact
        z_d   = self.unproj(z_c)          # (B, 256,  4, 4, 4) expanded
        recon = self.decoder(z_d)         # (B,   1, 64, 64, 64) logits
        return recon, vqo, z_c

    @torch.no_grad()
    def encode(self, x):
        """Returns compact 8-channel latent for diffusion training."""
        return self.proj(self.vq(self.encoder(x)).z_q)   # (B, 8, 4, 4, 4)

    @torch.no_grad()
    def decode(self, z_c):
        """Decodes 8-channel latent → full 64³ occupancy logits."""
        return self.decoder(self.unproj(z_c))             # (B, 1, 64, 64, 64)


# Sanity check
with torch.no_grad():
    dummy       = torch.randint(0, 2, (2, 1, 64, 64, 64)).float()  # binary input
    m           = VQVAE(K=128, latent_ch=8)
    recon, vqo, z_c = m(dummy)
    assert recon.shape == (2, 1, 64, 64, 64), f'Bad recon shape: {recon.shape}'
    assert z_c.shape   == (2, 8,  4,  4,  4),  f'Bad latent shape: {z_c.shape}'
print(f'VQ-VAE (occupancy) sanity check passed')
print(f'  Input  : (2, 1, 64, 64, 64)  binary')
print(f'  Latent : {tuple(z_c.shape)}  ← 8-ch for diffusion')
print(f'  Output : {tuple(recon.shape)}  logits')
print(f'  Params : {sum(p.numel() for p in m.parameters())/1e6:.1f}M')

# ── 8. Train VQ-VAE ───────────────────────────────────────────────────────────
CFG = SimpleNamespace(
    batch_size      = 16,
    num_steps       = 100000,
    lr              = 1e-4,
    warmup_steps    = 1000,
    mixed_precision = (device.type == 'cuda'),
    commit_weight   = 0.25,
    log_every       = 200,
    ckpt_dir        = Path('results/occupancy/checkpoints/vqvae'),
)
CFG.ckpt_dir.mkdir(parents=True, exist_ok=True)

train_loader = DataLoader(train_ds, batch_size=CFG.batch_size, shuffle=True,
                          num_workers=4, pin_memory=True, drop_last=True)
val_loader   = DataLoader(val_ds,   batch_size=CFG.batch_size, shuffle=False,
                          num_workers=4, pin_memory=True)

vqvae     = VQVAE(K=128, latent_ch=8).to(device)
optimizer = torch.optim.AdamW(vqvae.parameters(), lr=CFG.lr)
scaler    = GradScaler(enabled=CFG.mixed_precision)

def lr_lambda(step):
    if step < CFG.warmup_steps: return step / max(1, CFG.warmup_steps)
    p = (step - CFG.warmup_steps) / max(1, CFG.num_steps - CFG.warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * p))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

loss_history = {'step': [], 'recon': [], 'commit': [], 'usage': []}
data_iter    = iter(train_loader)
global_step  = 0

vqvae.train()
with tqdm(total=CFG.num_steps, desc='VQ-VAE 64³ (occupancy)') as pbar:
    while global_step < CFG.num_steps:
        try: x, _ = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            x, _ = next(data_iter)

        x = x.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=CFG.mixed_precision):
            recon, vqo, _ = vqvae(x)
            # Occupancy: binary cross-entropy on raw logits (no surface weighting)
            l_recon       = F.binary_cross_entropy_with_logits(recon, x)
            l_total       = l_recon + CFG.commit_weight * vqo.commit_loss

        scaler.scale(l_total).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(vqvae.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        global_step += 1
        pbar.update(1)

        if global_step % CFG.log_every == 0:
            loss_history['step'].append(global_step)
            loss_history['recon'].append(l_recon.item())
            loss_history['commit'].append(vqo.commit_loss.item())
            loss_history['usage'].append(vqo.usage * 100)
            vram = torch.cuda.max_memory_allocated(device)/1e6 if device.type=='cuda' else 0
            pbar.set_postfix(recon=f'{l_recon.item():.4f}',
                             usage=f'{vqo.usage*100:.0f}%',
                             vram=f'{vram:.0f}MB')

torch.save(vqvae.state_dict(), str(CFG.ckpt_dir / 'vqvae_final.pt'))
print('VQ-VAE (occupancy) training complete.')
if device.type == 'cuda':
    print(f'Peak VRAM: {torch.cuda.max_memory_allocated(device)/1e6:.0f} MB')

# ── 9. Plot VQ-VAE training curves ───────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

axes[0].plot(loss_history['step'], loss_history['recon'])
axes[0].set_title('Reconstruction Loss (BCE)')
axes[0].set_xlabel('Step')

axes[1].plot(loss_history['step'], loss_history['commit'], color='orange', label='commit')
axes[1].set_title('Commitment Loss')
axes[1].set_xlabel('Step')
axes[1].legend()

axes[2].plot(loss_history['step'], loss_history['usage'], color='green')
axes[2].set_title('Codebook Usage %  (target: >60%)')
axes[2].set_xlabel('Step')
axes[2].set_ylim(0, 100)
axes[2].axhline(60, color='red', linestyle='--', alpha=0.5, label='60% target')
axes[2].legend()

for ax in axes: ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / '09_vqvae_curves.png', dpi=120, bbox_inches='tight')
plt.close()

# ── 10. Visualize reconstructions ─────────────────────────────────────────────
vqvae.eval()
fig, axes = plt.subplots(4, 4, figsize=(12, 12))

with torch.no_grad():
    for i in range(4):
        x, sid = val_ds[i]
        x_in  = x.unsqueeze(0).to(device)
        with autocast(enabled=CFG.mixed_precision):
            recon, _, _ = vqvae(x_in)
        orig = x[0, :, :, 32].numpy()                                  # z=32 mid-slice
        rec  = torch.sigmoid(recon)[0, 0, :, :, 32].cpu().float().numpy()  # prob

        axes[i][0].imshow(orig, cmap='gray', vmin=0, vmax=1)
        axes[i][0].set_title(f'GT {i}',    fontsize=8)
        axes[i][1].imshow(rec,  cmap='gray', vmin=0, vmax=1)
        axes[i][1].set_title(f'Recon {i}', fontsize=8)
        axes[i][2].imshow(np.abs(orig - rec), cmap='hot', vmin=0, vmax=0.5)
        axes[i][2].set_title('|diff|', fontsize=8)
        axes[i][3].imshow((orig >= 0.5).astype(float), cmap='gray')
        axes[i][3].set_title('GT surface', fontsize=8)

for ax in axes.flat: ax.axis('off')
plt.suptitle('Occupancy Reconstructions — mid-slice z=32 (64³)', y=1.01)
plt.tight_layout()
plt.savefig(FIG_DIR / '10_vqvae_recon.png', dpi=120, bbox_inches='tight')
plt.close()

# ── 11. Extract latents for diffusion ─────────────────────────────────────────
LATENT_DIR = DATA_ROOT / 'latents' / 'occ_64'
LATENT_DIR.mkdir(parents=True, exist_ok=True)

vqvae.eval()
all_ds     = ChairDataset(DATA_ROOT, 'train', augment=False)
all_loader = DataLoader(all_ds, batch_size=16, shuffle=False, num_workers=4)

with torch.no_grad():
    for x_batch, sids in tqdm(all_loader, desc='Extracting latents'):
        x_batch = x_batch.to(device)
        with autocast(enabled=CFG.mixed_precision):
            z_c = vqvae.encode(x_batch)   # (B, 8, 4, 4, 4)
        for i, sid in enumerate(sids):
            np.save(str(LATENT_DIR / f'{sid}.npy'), z_c[i].cpu().float().numpy())

latent_files = list(LATENT_DIR.glob('*.npy'))
example      = np.load(str(latent_files[0]))
print(f'Saved {len(latent_files)} latents  shape: {example.shape}  (8-ch compact)')

# Normalization stats for DDPM
all_lats_np = np.stack([np.load(str(f)) for f in sorted(LATENT_DIR.glob('*.npy'))])
LAT_MEAN = float(all_lats_np.mean())
LAT_STD  = float(all_lats_np.std())
np.save(str(CFG.ckpt_dir / 'lat_mean.npy'), np.array(LAT_MEAN))
np.save(str(CFG.ckpt_dir / 'lat_std.npy'),  np.array(LAT_STD))
print(f'Latent stats: mean={LAT_MEAN:.4f}, std={LAT_STD:.4f}')

# ── 12. Diffusion models ──────────────────────────────────────────────────────

# --- DDPM ---
class DDPM(nn.Module):
    def __init__(self, T=1000, beta_start=1e-4, beta_end=0.02):
        super().__init__()
        betas   = torch.linspace(beta_start, beta_end, T)
        alphas  = 1.0 - betas
        a_bar   = torch.cumprod(alphas, 0)
        self.T  = T
        self.register_buffer('betas',   betas)
        self.register_buffer('a_bar',   a_bar)
        self.register_buffer('sqrt_a',  a_bar.sqrt())
        self.register_buffer('sqrt_1a', (1 - a_bar).sqrt())

    def q_sample(self, x0, t, noise=None):
        if noise is None: noise = torch.randn_like(x0)
        def c(buf): return buf[t].view(-1, *([1]*(x0.ndim-1)))
        return c(self.sqrt_a)*x0 + c(self.sqrt_1a)*noise, noise

    def p_loss(self, model, x0):
        t     = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)
        xt, e = self.q_sample(x0, t)
        return F.mse_loss(model(xt, t), e)


# --- 3D U-Net ---
class TimeEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim*4), nn.SiLU(), nn.Linear(dim*4, dim*4))
    def forward(self, t):
        half   = self.dim // 2
        freqs  = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args   = t[:,None].float() * freqs[None]
        emb    = torch.cat([args.sin(), args.cos()], -1)
        return self.mlp(emb)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, tdim):
        super().__init__()
        self.n1    = nn.GroupNorm(min(32, in_ch),  in_ch)
        self.c1    = nn.Conv3d(in_ch,  out_ch, 3, padding=1, bias=False)
        self.n2    = nn.GroupNorm(min(32, out_ch), out_ch)
        self.c2    = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.act   = nn.SiLU()
        self.tproj = nn.Linear(tdim, out_ch*2)
        self.skip  = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()
    def forward(self, x, te):
        h  = self.act(self.n1(x))
        h  = self.c1(h)
        ss = self.tproj(self.act(te)).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        sc, sh = ss.chunk(2, dim=1)
        h  = self.n2(h) * (1 + sc) + sh
        h  = self.act(h)
        h  = self.c2(h)
        return h + self.skip(x)


class UNet3D(nn.Module):
    """
    Operates on 8-channel latents of shape (B, 8, 4, 4, 4).
    base=64 keeps the model light — 8 input channels need far less capacity
    than 256, and we only have ~700 training latents.
    """
    def __init__(self, in_ch=8, base=64):
        super().__init__()
        tdim = base * 4
        self.temb = TimeEmb(base)
        self.d0   = ResBlock(in_ch,   base,   tdim)
        self.d1   = ResBlock(base,    base*2, tdim)
        self.b0   = ResBlock(base*2,  base*4, tdim)
        self.b1   = ResBlock(base*4,  base*2, tdim)
        self.u1   = ResBlock(base*4,  base*2, tdim)
        self.u0   = ResBlock(base*3,  base,   tdim)
        self.out  = nn.Sequential(
            nn.GroupNorm(min(32, base), base),
            nn.SiLU(),
            nn.Conv3d(base, in_ch, 1),
        )
    def forward(self, x, t):
        te = self.temb(t)
        h0 = self.d0(x,  te)
        h1 = self.d1(h0, te)
        h  = self.b0(h1, te)
        h  = self.b1(h,  te)
        h  = self.u1(torch.cat([h,  h1], 1), te)
        h  = self.u0(torch.cat([h,  h0], 1), te)
        return self.out(h)


# Sanity check — 8-channel latents of shape (4, 4, 4, 4)
with torch.no_grad():
    lat  = torch.randn(4, 8, 4, 4, 4)
    un   = UNet3D(in_ch=8)
    pred = un(lat, torch.tensor([500, 100, 200, 999]))
    assert pred.shape == lat.shape, f'Bad shape: {pred.shape}'
print(f'UNet3D sanity check passed — in/out {tuple(pred.shape)}')
print(f'UNet params: {sum(p.numel() for p in un.parameters())/1e6:.2f}M')

# ── 13. Train diffusion ───────────────────────────────────────────────────────
from torch.utils.data import TensorDataset as TDS

DIFF_CFG = SimpleNamespace(
    num_steps       = 100000,
    lr              = 2e-4,
    log_every       = 200,
    ckpt_dir        = Path('results/occupancy/checkpoints/diffusion'),
    mixed_precision = (device.type == 'cuda'),
)
DIFF_CFG.ckpt_dir.mkdir(parents=True, exist_ok=True)

# Load latent stats saved during extraction
LAT_MEAN = float(np.load(str(CFG.ckpt_dir / 'lat_mean.npy')))
LAT_STD  = float(np.load(str(CFG.ckpt_dir / 'lat_std.npy')))
print(f'Latent stats — mean: {LAT_MEAN:.4f}, std: {LAT_STD:.4f}')

# Load and normalize latents to ~N(0,1) before DDPM
all_lats = np.stack([np.load(str(f)) for f in sorted(LATENT_DIR.glob('*.npy'))])
all_lats_norm = (all_lats - LAT_MEAN) / (LAT_STD + 1e-8)
print(f'Normalized latents — mean: {all_lats_norm.mean():.4f}, std: {all_lats_norm.std():.4f}')
print(f'Latent tensor: {all_lats_norm.shape}  (N × 8 × 4 × 4 × 4 = {all_lats_norm[0].size} values each)')

lat_ds     = TDS(torch.from_numpy(all_lats_norm).float())
lat_loader = DataLoader(lat_ds, batch_size=16, shuffle=True,
                        num_workers=2, drop_last=True)

ddpm     = DDPM(T=1000).to(device)
unet     = UNet3D(in_ch=8).to(device)       # ← 8-channel latents
opt_d    = torch.optim.AdamW(unet.parameters(), lr=DIFF_CFG.lr)
scaler_d = GradScaler(enabled=DIFF_CFG.mixed_precision)

diff_losses = []
data_iter_d = iter(lat_loader)
diff_step   = 0

unet.train()
with tqdm(total=DIFF_CFG.num_steps, desc='Diffusion 8-ch (occupancy)') as pbar:
    while diff_step < DIFF_CFG.num_steps:
        try: (x0,) = next(data_iter_d)
        except StopIteration:
            data_iter_d = iter(lat_loader)
            (x0,) = next(data_iter_d)

        x0 = x0.to(device, non_blocking=True)
        opt_d.zero_grad(set_to_none=True)
        with autocast(enabled=DIFF_CFG.mixed_precision):
            loss = ddpm.p_loss(unet, x0)
        scaler_d.scale(loss).backward()
        scaler_d.unscale_(opt_d)
        torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
        scaler_d.step(opt_d)
        scaler_d.update()
        diff_step += 1
        pbar.update(1)

        if diff_step % DIFF_CFG.log_every == 0:
            diff_losses.append(loss.item())
            pbar.set_postfix(loss=f'{loss.item():.5f}')

torch.save({'unet': unet.state_dict(), 'step': diff_step},
           str(DIFF_CFG.ckpt_dir / 'unet_final.pt'))
print('Diffusion (occupancy) training complete.')

plt.figure(figsize=(8, 3))
plt.plot(range(DIFF_CFG.log_every, DIFF_CFG.num_steps + 1, DIFF_CFG.log_every), diff_losses)
plt.title('Diffusion Loss (MSE on normalized 8-ch latents)')
plt.xlabel('Step')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / '13_diffusion_loss.png', dpi=120, bbox_inches='tight')
plt.close()

# ── 14. DDIM Sampler ──────────────────────────────────────────────────────────
class DDIMSampler:
    def __init__(self, ddpm, steps=50):
        self.ddpm  = ddpm
        self.steps = steps
        T     = ddpm.T
        step  = T // steps
        self.ts = list(range(T-1, -1, -step))[:steps]

    @torch.no_grad()
    def sample(self, model, shape, device, eta=0.0):
        abar = self.ddpm.a_bar
        x    = torch.randn(shape, device=device)
        for i, t_cur in enumerate(self.ts):
            t_prv  = self.ts[i+1] if i+1 < len(self.ts) else -1
            at     = abar[t_cur]
            ap     = abar[t_prv] if t_prv >= 0 else torch.ones(1, device=device)
            tb     = torch.full((shape[0],), t_cur, device=device, dtype=torch.long)
            eps    = model(x, tb)
            x0p    = ((x - (1-at).sqrt()*eps) / at.sqrt()).clamp(-1, 1)
            sigma  = eta * ((1-ap)/(1-at)).sqrt() * (1 - at/ap).sqrt()
            x      = ap.sqrt()*x0p + (1-ap-sigma**2).sqrt()*eps + sigma*torch.randn_like(x)
        return x


sampler = DDIMSampler(ddpm, steps=50)
print('DDIM sampler ready.')

# ── 15. Generate + visualize ──────────────────────────────────────────────────
unet.eval()
vqvae.eval()

N_GEN = 8
print(f'Sampling {N_GEN} shapes via DDIM (50 steps)...')
t0 = time.time()

# Sample in normalized 8-channel latent space: (N, 8, 4, 4, 4)
z_gen = sampler.sample(unet, (N_GEN, 8, 4, 4, 4), device)

# Denormalize back to original latent scale before decoding
z_gen = z_gen * LAT_STD + LAT_MEAN

with torch.no_grad():
    with autocast(enabled=CFG.mixed_precision):
        occ_gen = torch.sigmoid(vqvae.decode(z_gen))   # (N, 1, 64, 64, 64) prob

print(f'Inference time : {(time.time()-t0)/N_GEN:.2f}s per shape')
print(f'Occupancy range: [{occ_gen.min():.3f}, {occ_gen.max():.3f}]')

fig, axes = plt.subplots(2, N_GEN//2, figsize=(16, 5))
for i, ax in enumerate(axes.flat):
    occ = occ_gen[i, 0].cpu().float().numpy()
    ax.imshow(occ[:, :, 32], cmap='gray', vmin=0, vmax=1)   # z=32 mid-slice for 64³
    ax.set_title(f'Gen {i}', fontsize=8)
    ax.axis('off')
plt.suptitle('Generated chairs — Occupancy mid-slice (z=32, 64³)')
plt.tight_layout()
plt.savefig(FIG_DIR / '15_generated_slices.png', dpi=120, bbox_inches='tight')
plt.close()

# ── 16. Quick evaluation (Stage 1) ────────────────────────────────────────────
from skimage.measure import marching_cubes

def occ_to_pc(occ_prob, n=2048):
    try:
        verts, _, _, _ = marching_cubes(occ_prob, level=0.5)   # ← 0.5 for occupancy
        verts = verts / np.array(occ_prob.shape)
        if len(verts) == 0: return None
        idx = np.random.choice(len(verts), n, replace=(len(verts) < n))
        return verts[idx].astype(np.float32)
    except Exception:
        return None

def chamfer(p1, p2):
    a = torch.from_numpy(p1).float()
    b = torch.from_numpy(p2).float()
    d = torch.cdist(a, b)
    return (d.min(1).values.mean() + d.min(0).values.mean()).item()

def iou(pred_prob, gt_vox):
    p = (pred_prob >= 0.5).astype(float)   # ← occupied where prob ≥ 0.5
    g = (gt_vox > 0).astype(float)
    return (p * g).sum() / ((p + g) > 0).sum()

vqvae.eval()
test_ds = ChairDataset(DATA_ROOT, 'test', augment=False)

chds, ious = [], []
for i in tqdm(range(len(test_ds)), desc='Eval'):
    x, sid = test_ds[i]
    x_in = x.unsqueeze(0).to(device)
    with torch.no_grad(), autocast(enabled=CFG.mixed_precision):
        recon, _, _ = vqvae(x_in)           # 3-value unpack (logits)
    pred = torch.sigmoid(recon)[0, 0].cpu().float().numpy()   # prob
    gt   = x[0].numpy()

    pp, gp = occ_to_pc(pred), occ_to_pc(gt)
    if pp is not None and gp is not None:
        chds.append(chamfer(pp, gp))

    vox_path = DATA_ROOT / 'processed' / 'voxel_64' / f'{sid}.npy'   # 64³ voxel dir
    if vox_path.exists():
        ious.append(iou(pred, np.load(str(vox_path))))

print(f'\n=== Stage 1 Results — OCCUPANCY ({len(test_ds)} test shapes) ===')
print(f'Chamfer Distance : {np.mean(chds):.6f}  (n={len(chds)})')
print(f'IoU              : {np.mean(ious):.4f}  (n={len(ious)})')
if device.type == 'cuda':
    print(f'Peak VRAM        : {torch.cuda.max_memory_allocated(device)/1e6:.0f} MB')

# ── 17. 3D surface visualization (optional — needs matplotlib 3D) ──────────────
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage.measure import marching_cubes

fig = plt.figure(figsize=(16, 4))
for i in range(4):
    occ = occ_gen[i, 0].cpu().float().numpy()
    try:
        verts, faces, _, _ = marching_cubes(occ, level=0.5)   # ← 0.5 for occupancy
        ax = fig.add_subplot(1, 4, i+1, projection='3d')
        mesh = Poly3DCollection(verts[faces], alpha=0.7, facecolor='steelblue', edgecolor='none')
        ax.add_collection3d(mesh)
        ax.set_xlim(0, 64); ax.set_ylim(0, 64); ax.set_zlim(0, 64)
        ax.set_title(f'Generated {i}', fontsize=9)
        ax.axis('off')
    except Exception as e:
        print(f'Shape {i}: no surface — {e}')
plt.suptitle('Generated Chair Surfaces — Occupancy (64³)')
plt.tight_layout()
plt.savefig(FIG_DIR / '17_generated_surfaces.png', dpi=120, bbox_inches='tight')
plt.close()

print('\nAll figures saved to:', FIG_DIR.resolve())
print('Done.')
