"""
Paired per-shape reconstruction comparison: TSDF vs Occupancy.

NO RETRAINING — runs the SAME 100 test chairs (matched by shape ID) through both
frozen VQ-VAE checkpoints and records per-shape Chamfer and IoU for each model.
Because the identical chair is evaluated in both models, we can do a PAIRED
comparison (per-shape deltas + paired significance tests), which removes
between-shape variance and is far more informative than global means.

Outputs (under results/comparison/):
  - recon_per_shape.csv      per-shape metrics for both models + deltas
  - recon_paired.md          mean±std, win rates, paired t-test, Wilcoxon, Cohen's dz
  - recon_paired.png         per-shape scatter + delta histograms

Usage:  python eval_recon_paired.py
"""
import json, math, random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm
from skimage.measure import marching_cubes
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATA_ROOT = Path('data_modelnet')
N_POINTS  = 2048
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ── Models (architecture identical to the training scripts) ───────────────────
class ConvBlock(nn.Module):
    def __init__(self, i, o, s=1):
        super().__init__()
        self.block = nn.Sequential(nn.Conv3d(i, o, 3, s, 1, bias=False),
                                   nn.GroupNorm(min(32, o), o), nn.SiLU(inplace=True))
    def forward(self, x): return self.block(x)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(ConvBlock(1,32,1), ConvBlock(32,64,2), ConvBlock(64,128,2),
                                 ConvBlock(128,256,2), ConvBlock(256,256,2))
    def forward(self, x): return self.net(x)

class VQBottleneck(nn.Module):
    def __init__(self, K=128, D=256):
        super().__init__()
        emb = F.normalize(torch.randn(K, D), dim=1)
        self.register_buffer('embedding', emb)
        self.register_buffer('cluster_size', torch.ones(K))
        self.register_buffer('embed_avg', emb.clone())
    def forward(self, z_e):
        B, D, H, W, L = z_e.shape
        flat = z_e.permute(0,2,3,4,1).contiguous().view(-1, D).float()
        d = flat.pow(2).sum(1, keepdim=True) - 2*flat @ self.embedding.t() + self.embedding.pow(2).sum(1)
        idx = d.argmin(1)
        return self.embedding[idx].view(B,H,W,L,D).permute(0,4,1,2,3).contiguous()

class UpBlock(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.block = nn.Sequential(nn.ConvTranspose3d(i, o, 4, 2, 1, bias=False),
                                   nn.GroupNorm(min(32, o), o), nn.SiLU(inplace=True))
    def forward(self, x): return self.block(x)

class TSDFDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.up0, self.up1, self.up2, self.up3 = UpBlock(256,256), UpBlock(256,128), UpBlock(128,64), UpBlock(64,32)
        self.head = nn.Sequential(nn.Conv3d(32,1,3,padding=1), nn.Tanh())
    def forward(self, z): return self.head(self.up3(self.up2(self.up1(self.up0(z)))))

class OccupancyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.up0, self.up1, self.up2, self.up3 = UpBlock(256,256), UpBlock(256,128), UpBlock(128,64), UpBlock(64,32)
        self.head = nn.Conv3d(32,1,3,padding=1)
    def forward(self, z): return self.head(self.up3(self.up2(self.up1(self.up0(z)))))

class VQVAE(nn.Module):
    def __init__(self, rep):
        super().__init__()
        self.encoder = Encoder(); self.vq = VQBottleneck()
        self.proj = nn.Conv3d(256, 8, 1); self.unproj = nn.Conv3d(8, 256, 1)
        self.decoder = TSDFDecoder() if rep == 'tsdf' else OccupancyDecoder()
    @torch.no_grad()
    def recon(self, x):
        z = self.proj(self.vq(self.encoder(x)))
        return self.decoder(self.unproj(z))

def load_vqvae(rep):
    m = VQVAE(rep).to(device).eval()
    sd = torch.load(str(Path('results')/rep/'checkpoints'/'vqvae'/'vqvae_final.pt'), map_location=device)
    m.load_state_dict(sd)
    return m

# ── Surface / metric helpers (native per-representation space) ────────────────
def field_to_pc(field_np, level, seed, n=N_POINTS):
    try:
        verts, _, _, _ = marching_cubes(field_np, level=level)
        if len(verts) == 0: return None
        verts = verts / np.array(field_np.shape)
        rng = np.random.default_rng(seed)               # fixed per shape → reproducible
        idx = rng.choice(len(verts), n, replace=(len(verts) < n))
        return verts[idx].astype(np.float32)
    except Exception:
        return None

def chamfer(p1, p2):
    a, b = torch.from_numpy(p1).to(device), torch.from_numpy(p2).to(device)
    d = torch.cdist(a, b)
    return (d.min(1).values.mean() + d.min(0).values.mean()).item()

def iou(pred_occ, gt_vox):
    p = pred_occ.astype(float); g = (gt_vox > 0).astype(float)
    return float((p*g).sum() / (((p+g) > 0).sum() + 1e-9))

# ── Run both models over the shared test split ────────────────────────────────
ids = (DATA_ROOT/'splits'/'test.txt').read_text().splitlines()
ids = [s for s in ids if s and (DATA_ROOT/'processed'/'voxel_64'/f'{s}.npy').exists()]
print(f'Paired recon eval over {len(ids)} shared test chairs (no retraining)')

vq = {'tsdf': load_vqvae('tsdf'), 'occupancy': load_vqvae('occupancy')}

rows = []
for i, sid in enumerate(tqdm(ids, desc='paired recon')):
    gt_vox  = np.load(str(DATA_ROOT/'processed'/'voxel_64'/f'{sid}.npy'))
    gt_tsdf = np.load(str(DATA_ROOT/'processed'/'tsdf_64'/f'{sid}.npy')).astype(np.float32)

    # --- TSDF model (native level 0.0, GT = continuous TSDF field) ---
    x_t = torch.from_numpy(gt_tsdf).unsqueeze(0).unsqueeze(0).to(device)
    f_t = vq['tsdf'].recon(x_t)[0,0].cpu().float().numpy()
    iou_t = iou(f_t <= 0.0, gt_vox)
    pp_t = field_to_pc(f_t,    0.0, seed=1000+i)
    gp_t = field_to_pc(gt_tsdf, 0.0, seed=1000+i)
    cd_t = chamfer(pp_t, gp_t) if (pp_t is not None and gp_t is not None) else np.nan

    # --- Occupancy model (native level 0.5, GT = binary voxel grid) ---
    x_o = torch.from_numpy(gt_vox.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
    f_o = torch.sigmoid(vq['occupancy'].recon(x_o))[0,0].cpu().float().numpy()
    iou_o = iou(f_o >= 0.5, gt_vox)
    pp_o = field_to_pc(f_o,                       0.5, seed=1000+i)
    gp_o = field_to_pc(gt_vox.astype(np.float32), 0.5, seed=1000+i)
    cd_o = chamfer(pp_o, gp_o) if (pp_o is not None and gp_o is not None) else np.nan

    rows.append(dict(shape_id=sid, chamfer_tsdf=cd_t, chamfer_occ=cd_o,
                     iou_tsdf=iou_t, iou_occ=iou_o))

# ── Assemble arrays (drop any shape with a failed Chamfer on either side) ──────
import csv as _csv
OUT = Path('results/comparison'); OUT.mkdir(parents=True, exist_ok=True)
with open(OUT/'recon_per_shape.csv', 'w', newline='') as fh:
    w = _csv.writer(fh)
    w.writerow(['shape_id','chamfer_tsdf','chamfer_occ','d_chamfer(T-O)',
                'iou_tsdf','iou_occ','d_iou(T-O)'])
    for r in rows:
        w.writerow([r['shape_id'], f"{r['chamfer_tsdf']:.6f}", f"{r['chamfer_occ']:.6f}",
                    f"{r['chamfer_tsdf']-r['chamfer_occ']:.6f}",
                    f"{r['iou_tsdf']:.6f}", f"{r['iou_occ']:.6f}",
                    f"{r['iou_tsdf']-r['iou_occ']:.6f}"])

ct = np.array([r['chamfer_tsdf'] for r in rows])
co = np.array([r['chamfer_occ']  for r in rows])
it = np.array([r['iou_tsdf'] for r in rows])
io = np.array([r['iou_occ'] for r in rows])
mask = ~(np.isnan(ct) | np.isnan(co))
ct, co = ct[mask], co[mask]
it, io = it[mask], io[mask]      # keep aligned
n = len(ct)

def paired_block(a, b, lower_is_better, name):
    """a = TSDF per-shape, b = Occupancy per-shape."""
    d = a - b                                       # delta (TSDF - OCC)
    if lower_is_better:
        tsdf_wins = int((a < b).sum())
    else:
        tsdf_wins = int((a > b).sum())
    t_stat, t_p = stats.ttest_rel(a, b)
    try:
        w_stat, w_p = stats.wilcoxon(a, b)
    except ValueError:
        w_stat, w_p = float('nan'), float('nan')
    dz = d.mean() / (d.std(ddof=1) + 1e-12)         # Cohen's dz (paired effect size)
    return dict(name=name, lower_is_better=lower_is_better, n=n,
                tsdf_mean=float(a.mean()), tsdf_std=float(a.std(ddof=1)),
                occ_mean=float(b.mean()),  occ_std=float(b.std(ddof=1)),
                delta_mean=float(d.mean()), delta_std=float(d.std(ddof=1)),
                tsdf_win_rate=tsdf_wins/n, t_p=float(t_p), wilcoxon_p=float(w_p),
                cohen_dz=float(dz))

cd_blk  = paired_block(ct, co, True,  'Chamfer')
iou_blk = paired_block(it, io, False, 'IoU')

# ── Markdown report ───────────────────────────────────────────────────────────
def winline(blk):
    better = 'TSDF' if (blk['delta_mean'] < 0) == blk['lower_is_better'] else 'Occupancy'
    arrow = '↓' if blk['lower_is_better'] else '↑'
    return better, arrow

def md_block(blk):
    better, arrow = winline(blk)
    sig = 'significant' if blk['wilcoxon_p'] < 0.05 else 'NOT significant'
    return f"""### {blk['name']} {arrow}  (paired, n={blk['n']})

| | mean ± std (over shapes) |
|---|---|
| TSDF | {blk['tsdf_mean']:.5f} ± {blk['tsdf_std']:.5f} |
| Occupancy | {blk['occ_mean']:.5f} ± {blk['occ_std']:.5f} |
| **Δ (TSDF − OCC)** | **{blk['delta_mean']:+.5f} ± {blk['delta_std']:.5f}** |

- TSDF wins on **{blk['tsdf_win_rate']*100:.0f}%** of the {blk['n']} chairs
- Paired t-test p = {blk['t_p']:.2e} · Wilcoxon signed-rank p = {blk['wilcoxon_p']:.2e} → **{sig}** at α=0.05
- Effect size Cohen's d_z = {blk['cohen_dz']:+.3f}
- Better model: **{better}**
"""

md = f"""# Paired Per-Shape Reconstruction — TSDF vs Occupancy

Same 100 test chairs run through both frozen VQ-VAE checkpoints (no retraining),
matched by shape ID. Paired comparison removes between-shape variance.

{md_block(iou_blk)}
{md_block(cd_blk)}

## Notes
- **IoU is the cleanest paired metric**: both models scored against the *same*
  binary GT voxel grid, fully shared space, fully deterministic.
- **Chamfer** uses each model's native surface (TSDF @ 0.0 vs occupancy @ 0.5)
  against its own native GT; vertex subsampling is seeded per shape for
  reproducibility. The Δ therefore mixes model quality with a small
  surface-definition difference — read it alongside IoU.
- Per-shape numbers in `recon_per_shape.csv`. Significance via paired t-test and
  Wilcoxon signed-rank (the latter is non-parametric and robust to the skewed
  Chamfer distribution).
"""
(OUT/'recon_paired.md').write_text(md)
json.dump({'chamfer': cd_blk, 'iou': iou_blk}, open(OUT/'recon_paired.json','w'), indent=2)

# ── Figure: scatter (TSDF vs OCC) + delta histograms ──────────────────────────
fig, ax = plt.subplots(2, 2, figsize=(13, 10))
# IoU scatter
ax[0,0].scatter(io, it, s=18, alpha=0.6, color='#3b6fb0')
lim = [min(io.min(), it.min())-0.02, max(io.max(), it.max())+0.02]
ax[0,0].plot(lim, lim, 'k--', lw=1, alpha=0.6)
ax[0,0].set_xlabel('Occupancy IoU'); ax[0,0].set_ylabel('TSDF IoU')
ax[0,0].set_title('Per-shape IoU (above y=x → TSDF better)'); ax[0,0].grid(alpha=0.3)
# IoU delta hist
di = it - io
ax[0,1].hist(di, bins=25, color='#3b6fb0', alpha=0.8)
ax[0,1].axvline(0, color='k', ls='--', lw=1); ax[0,1].axvline(di.mean(), color='red', lw=2, label=f'mean {di.mean():+.3f}')
ax[0,1].set_title('Δ IoU (TSDF − OCC)'); ax[0,1].legend(); ax[0,1].grid(alpha=0.3)
# Chamfer scatter
ax[1,0].scatter(co, ct, s=18, alpha=0.6, color='#d9622b')
lim2 = [min(co.min(), ct.min())*0.95, max(co.max(), ct.max())*1.05]
ax[1,0].plot(lim2, lim2, 'k--', lw=1, alpha=0.6)
ax[1,0].set_xlabel('Occupancy Chamfer'); ax[1,0].set_ylabel('TSDF Chamfer')
ax[1,0].set_title('Per-shape Chamfer (below y=x → TSDF better)'); ax[1,0].grid(alpha=0.3)
# Chamfer delta hist
dc = ct - co
ax[1,1].hist(dc, bins=25, color='#d9622b', alpha=0.8)
ax[1,1].axvline(0, color='k', ls='--', lw=1); ax[1,1].axvline(dc.mean(), color='red', lw=2, label=f'mean {dc.mean():+.4f}')
ax[1,1].set_title('Δ Chamfer (TSDF − OCC)'); ax[1,1].legend(); ax[1,1].grid(alpha=0.3)
plt.suptitle('Paired per-shape reconstruction — TSDF vs Occupancy (n=%d)' % n, fontsize=14)
plt.tight_layout()
plt.savefig(OUT/'recon_paired.png', dpi=130, bbox_inches='tight')
plt.close()

print('\n' + md)
print('Wrote: recon_per_shape.csv, recon_paired.md, recon_paired.json, recon_paired.png')
