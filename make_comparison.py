"""Aggregate results/<rep>/metrics.json into an N-way comparison (table, CSV, figure)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path('results')
OUT  = ROOT / 'comparison'
OUT.mkdir(parents=True, exist_ok=True)

ORDER = ['tsdf', 'occupancy', 'triplane']
LABEL = {'tsdf': 'TSDF', 'occupancy': 'Occupancy', 'triplane': 'Triplane'}
COLOR = {'tsdf': '#3b6fb0', 'occupancy': '#d9622b', 'triplane': '#2e8b57'}
reps = [r for r in ORDER if (ROOT / r / 'metrics.json').exists()]
M = {r: json.loads((ROOT / r / 'metrics.json').read_text()) for r in reps}

def gv(r, *keys):
    d = M[r]
    for k in keys: d = d[k]
    return d

# metric spec: (label, path, lower_is_better, is_gen)
METRICS = [
    ('Reconstruction Chamfer', ('reconstruction', 'chamfer'),    True,  False),
    ('Reconstruction IoU',     ('reconstruction', 'iou'),        False, False),
    ('Generation MMD',         ('generation', 'mmd', 'mean'),     True,  True),
    ('Generation Coverage',    ('generation', 'cov', 'mean'),     False, True),
    ('Generation JSD',         ('generation', 'jsd', 'mean'),     True,  True),
]

def winner(path, lower):
    vals = {r: gv(r, *path) for r in reps}
    return (min if lower else max)(vals, key=vals.get)

# ── CSV ───────────────────────────────────────────────────────────────────────
csv = ['metric,' + ','.join(reps)]
for label, path, lower, is_gen in METRICS:
    row = [label]
    for r in reps:
        v = gv(r, *path)
        if is_gen:
            s = gv(r, *path[:-1], 'std')
            row.append(f'{v:.6f}+-{s:.6f}')
        else:
            row.append(f'{v:.6f}')
    csv.append(','.join(row))
for label, key in [('VQ-VAE params (M)', 'vqvae_params_m'), ('UNet params (M)', 'unet_params_m'),
                   ('Peak VRAM (MB, eval)', 'peak_vram_mb_eval')]:
    csv.append(label + ',' + ','.join(str(gv(r, 'compute', key)) for r in reps))
(OUT / 'summary.csv').write_text('\n'.join(csv) + '\n')

# ── Markdown ──────────────────────────────────────────────────────────────────
def cell(r, path, lower, is_gen):
    v = gv(r, *path)
    txt = (f'{v:.4f} ± {gv(r, *path[:-1], "std"):.4f}') if is_gen else (f'{v:.5f}' if lower else f'{v:.4f}')
    if winner(path, lower) == r:
        txt = f'**{txt}**'
    return txt

head = '| Metric | ' + ' | '.join(LABEL[r] for r in reps) + ' | Winner |'
sep  = '|' + '---|' * (len(reps) + 2)
lines = [head, sep]
arrows = {'Reconstruction Chamfer': '↓', 'Reconstruction IoU': '↑', 'Generation MMD': '↓',
          'Generation Coverage': '↑', 'Generation JSD': '↓'}
for label, path, lower, is_gen in METRICS:
    cells = ' | '.join(cell(r, path, lower, is_gen) for r in reps)
    lines.append(f'| {label} {arrows[label]} | {cells} | {LABEL[winner(path, lower)]} |')
params = ' | '.join(f"{gv(r,'compute','vqvae_params_m')}/{gv(r,'compute','unet_params_m')}" for r in reps)
lines.append(f'| Params VQ/UNet (M) | {params} | — |')
table = '\n'.join(lines)

md = f"""# 3D Representation Ablation — TSDF vs Occupancy vs Triplane

Same encoder, VQ bottleneck, 8×4×4×4 diffusion latent, 3D-UNet diffusion, and
training budget (100k + 100k steps, ModelNet40 chairs at 64³). Only the
representation-specific decoder/target differs. Triplane (Option A) decodes the
shared latent via three 2D feature planes + an MLP and is supervised with the
**same TSDF target** as the TSDF baseline.

{table}

Generation metrics are mean ± std over 3 independent sample sets of 256 shapes.

## Conclusion

Under an otherwise controlled architecture and training budget, the
representation choice changes the reconstruction–generation trade-off. TSDF
improves reconstruction quality, while occupancy substantially improves
distributional generation metrics in this limited-data latent-diffusion setting.

## Protocol notes / caveats

- **Generation error bars are sampling-variance only** (K=3 independent sample
  sets from the same checkpoint); training-variance (multi-seed) bars are deferred.
- Surfaces are extracted in each representation's native space (TSDF/triplane
  zero-crossing, occupancy 0.5 iso-surface).
- **Axis note:** TSDF vs occupancy is an *output-target* axis; triplane is a
  *decoder-architecture* axis supervised with the TSDF target. The three are
  compared as "representations" per the proposal, but they do not lie on a single
  axis.
"""
(OUT / 'summary.md').write_text(md)

# ── Figure ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 5, figsize=(22, 4.2))
cols = [COLOR[r] for r in reps]
labs = [LABEL[r] for r in reps]
for ax, (label, path, lower, is_gen) in zip(axes, METRICS):
    vals = [gv(r, *path) for r in reps]
    errs = [gv(r, *path[:-1], 'std') for r in reps] if is_gen else None
    bars = ax.bar(labs, vals, yerr=errs, color=cols, capsize=6, error_kw={'elinewidth': 1.4})
    ax.set_title(f'{label} {arrows[label]}', fontsize=12, fontweight='bold')
    ax.grid(True, axis='y', alpha=0.3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
    ax.margins(y=0.18)
    ax.tick_params(axis='x', labelsize=9)
plt.suptitle('TSDF vs Occupancy vs Triplane — Reconstruction (left 2) and Generation (right 3, mean±std)', fontsize=13)
plt.tight_layout()
plt.savefig(OUT / 'metrics_comparison.png', dpi=130, bbox_inches='tight')
plt.close()

print(f'reps: {reps}')
print('\n' + md)
print('Wrote: summary.md, summary.csv, metrics_comparison.png')
