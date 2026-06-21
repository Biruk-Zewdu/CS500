"""
analyze_latents.py — Idea 2: a TRAINING-FREE "diffusability" predictor.

Question
--------
Why does occupancy generate best while TSDF reconstructs best? One hypothesis is
that the *latent distribution* the small DDPM must learn is simply easier for
some representations. This script tests that WITHOUT running the diffusion model
at all: it reads the saved per-shape latents and measures geometric properties of
the latent set that are known to make a distribution easy/hard to denoise:

  * intrinsic dimensionality   (TwoNN estimator)            lower  -> easier
  * PCA participation ratio     + #PCs for 90/95% variance   lower  -> easier
  * non-Gaussianity            (whiten -> |excess kurtosis|, |skew|, KS-to-normal)
                                                             lower  -> easier
  * nearest-neighbour spacing CV (clumpiness / multimodality) lower -> easier
  * (optional) codebook usage + normalized entropy           needs VQ-VAE ckpt

All metrics are scale-invariant (a single global latent scaling, as the DDPM
uses, leaves them unchanged), so the result does not depend on any checkpoint.
Each metric gets a subsample confidence interval so the *differences between
representations* are themselves quantified, not just three bare points.

Finally it lines the latent metrics up against the measured generation quality
(JSD from results/<rep>/metrics.json, if present) and reports the rank agreement.

Inputs : data_modelnet/latents/{tsdf_64, occ_64, triplane_64}/*.npy
Outputs: results/diffusability/latent_stats.{json,md}, latent_stats.png

Usage
-----
    python analyze_latents.py                       # all three reps
    python analyze_latents.py --reps tsdf occupancy
    python analyze_latents.py --with_codebook       # also re-encode (needs ckpts)
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import kurtosis, skew, kstest, spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Idea 2 is deliberately torch-free (no model needed). The small data helpers are
# inlined here; the optional --with_codebook path imports ablation_common lazily.
REPS = ('tsdf', 'occupancy', 'triplane')


def set_seed(seed):
    np.random.seed(seed)


def latent_dir(rep, data_root):
    tag = 'occ' if rep == 'occupancy' else rep
    return Path(data_root) / 'latents' / f'{tag}_64'


def load_latent_stack(rep, data_root, min_n=16):
    d = latent_dir(rep, data_root)
    files = sorted(d.glob('*.npy'))
    arrs, ids = [], []
    for f in files:
        try:
            arrs.append(np.load(str(f)))           # skips zero-byte / corrupt files
            ids.append(f.stem)
        except Exception:
            continue
    if len(arrs) < min_n:
        raise FileNotFoundError(
            f'Only {len(arrs)} valid latents under {d} (need >= {min_n}). '
            f'On this machine most latent .npy are zero-byte placeholders — '
            f'run on the GPU box where the real latents live.')
    if len(arrs) < len(files):
        print(f'[{rep}] WARNING: skipped {len(files)-len(arrs)} empty/corrupt latents '
              f'({len(arrs)}/{len(files)} usable)')
    return np.stack(arrs).astype(np.float32), ids


def list_split_ids(split, data_root):
    return [s for s in (Path(data_root) / 'splits' / f'{split}.txt').read_text().splitlines() if s]


# ── latent geometry metrics ────────────────────────────────────────────────
def twonn_dim(X, discard=0.1):
    """Facco et al. (2017) TwoNN intrinsic-dimension estimator."""
    tree = cKDTree(X)
    d, _ = tree.query(X, k=3, workers=-1)          # col 0 is the point itself (=0)
    r1, r2 = d[:, 1], d[:, 2]
    m = r1 > 0
    mu = np.sort(r2[m] / r1[m])
    N = len(mu)
    Femp = np.arange(1, N + 1) / N
    keep = max(8, int(N * (1 - discard)))          # drop the noisy upper tail
    x = np.log(mu[:keep])
    y = -np.log(1.0 - Femp[:keep] + 1e-12)
    return float(np.sum(x * y) / np.sum(x * x))     # slope through the origin


def pca_stats(X):
    Xc = X - X.mean(0)
    s = np.linalg.svd(Xc, compute_uv=False)
    lam = (s ** 2) / (len(X) - 1)
    lam = lam[lam > 0]
    pr = float((lam.sum() ** 2) / (np.square(lam).sum()))   # participation ratio
    cum = np.cumsum(lam) / lam.sum()
    n90 = int(np.searchsorted(cum, 0.90) + 1)
    n95 = int(np.searchsorted(cum, 0.95) + 1)
    return pr, n90, n95, cum


def nongaussianity(X):
    """Whiten (decorrelate + unit variance), then measure deviation from N(0,1)."""
    Xc = X - X.mean(0)
    U, s, _ = np.linalg.svd(Xc, full_matrices=False)
    k = int((s > s.max() * 1e-3).sum())             # numerical rank (<= N-1)
    W = U[:, :k] * np.sqrt(len(X) - 1)              # unit-variance decorrelated coords
    exk = float(np.mean(np.abs(kurtosis(W, axis=0, fisher=True))))
    sk = float(np.mean(np.abs(skew(W, axis=0))))
    ks = float(np.mean([kstest(W[:, j], 'norm').statistic for j in range(k)]))
    return exk, sk, ks, k


def nn_cv(X):
    tree = cKDTree(X)
    d, _ = tree.query(X, k=2, workers=-1)
    nn = d[:, 1]
    return float(nn.mean()), float(nn.std() / (nn.mean() + 1e-12))


def all_scalar_metrics(X):
    """Return the dict of scalar diffusability metrics for a latent matrix X."""
    pr, n90, n95, _ = pca_stats(X)
    exk, sk, ks, rank = nongaussianity(X)
    nn_mean, nn_cv_ = nn_cv(X)
    return {
        'intrinsic_dim_twonn': twonn_dim(X),
        'pca_participation_ratio': pr,
        'pca_n_comp_90': n90,
        'pca_n_comp_95': n95,
        'nongauss_excess_kurtosis': exk,
        'nongauss_abs_skew': sk,
        'nongauss_ks_to_normal': ks,
        'nn_dist_mean': nn_mean,
        'nn_dist_cv': nn_cv_,
        'numerical_rank': rank,
    }


def subsample_ci(X, frac, n_boot, seed):
    """Mean +/- std of every scalar metric over `n_boot` random subsamples."""
    rng = np.random.default_rng(seed)
    N = len(X)
    m = max(16, int(frac * N))
    acc = {}
    for _ in range(n_boot):
        idx = rng.choice(N, m, replace=False)       # without replacement -> no dup zeros
        for k, v in all_scalar_metrics(X[idx]).items():
            acc.setdefault(k, []).append(v)
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in acc.items()}


# ── optional: codebook usage from the frozen VQ-VAE ────────────────────────
def codebook_usage(rep, data_root, device):
    import torch
    import ablation_common as C            # lazy: only this path needs torch/models
    vq = C.load_vqvae(rep, device)
    ids = list_split_ids('train', data_root)
    sub = 'voxel_64' if rep == 'occupancy' else 'tsdf_64'
    counts = np.zeros(vq.vq.K, dtype=np.float64)
    for sid in ids:
        f = data_root / 'processed' / sub / f'{sid}.npy'
        if not f.exists():
            continue
        arr = np.load(str(f)).astype(np.float32)
        x = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)
        idx = vq.encode_indices(x).reshape(-1).cpu().numpy()
        np.add.at(counts, idx, 1.0)
    used = int((counts > 0).sum())
    p = counts / counts.sum()
    p = p[p > 0]
    ent = float(-(p * np.log2(p)).sum() / np.log2(vq.vq.K))   # normalized [0,1]
    return {'codebook_used': used, 'codebook_frac': used / vq.vq.K, 'codebook_entropy_norm': ent}


# ── read measured generation quality (if eval already ran) ──────────────────
def read_gen_jsd(rep, results_root=Path('results')):
    p = results_root / rep / 'metrics.json'
    if not p.exists():
        return None
    try:
        return float(json.loads(p.read_text())['generation']['jsd']['mean'])
    except Exception:
        return None


# ── main ────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', nargs='+', default=list(REPS))
    ap.add_argument('--data_root', default='data_modelnet')
    ap.add_argument('--out', default='results/diffusability')
    ap.add_argument('--subsample_frac', type=float, default=0.8)
    ap.add_argument('--n_boot', type=int, default=100)
    ap.add_argument('--with_codebook', action='store_true',
                    help='also compute codebook usage (requires VQ-VAE checkpoints)')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    data_root = Path(args.data_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    device = None
    if args.with_codebook:
        import torch
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    results = {}
    for rep in args.reps:
        try:
            X, ids = load_latent_stack(rep, data_root)
        except FileNotFoundError as e:
            print(f'[{rep}] skipped: {e}')
            continue
        Xf = X.reshape(len(X), -1).astype(np.float64)        # (N, 512) per-shape latents
        print(f'[{rep}] N={len(Xf)}  dim={Xf.shape[1]}')

        point = all_scalar_metrics(Xf)                        # full-set point estimate
        ci = subsample_ci(Xf, args.subsample_frac, args.n_boot, args.seed)
        entry = {'n_shapes': len(Xf), 'latent_dim': Xf.shape[1],
                 'point_estimate': point, 'subsample_mean_std': ci,
                 'gen_jsd': read_gen_jsd(rep)}

        if args.with_codebook:
            try:
                entry['codebook'] = codebook_usage(rep, data_root, device)
                print(f'[{rep}] codebook: {entry["codebook"]}')
            except Exception as e:
                print(f'[{rep}] codebook skipped: {e}')

        results[rep] = entry
        print(f'[{rep}] intrinsic_dim={point["intrinsic_dim_twonn"]:.2f}  '
              f'PR={point["pca_participation_ratio"]:.2f}  '
              f'kurt={point["nongauss_excess_kurtosis"]:.3f}  '
              f'nn_cv={point["nn_dist_cv"]:.3f}  gen_jsd={entry["gen_jsd"]}')

    reps_present = [r for r in args.reps if r in results]
    if not reps_present:
        print('No representations had usable latents — nothing to write.')
        return

    # ── rank agreement with measured generation quality (lower JSD = better) ──
    reps_with_jsd = [r for r in reps_present if results[r]['gen_jsd'] is not None]
    rank_report = {}
    if len(reps_with_jsd) >= 3:
        jsd = np.array([results[r]['gen_jsd'] for r in reps_with_jsd])
        # for a good "easier -> better generation" predictor, the metric should
        # rank-correlate POSITIVELY with JSD (higher metric -> harder -> worse).
        for key in results[reps_with_jsd[0]]['point_estimate']:
            vals = np.array([results[r]['point_estimate'][key] for r in reps_with_jsd])
            rho, _ = spearmanr(vals, jsd)
            rank_report[key] = float(rho)

    payload = {'config': vars(args), 'reps': results,
               'rank_corr_with_gen_jsd': rank_report,
               'note': 'Spearman rho over the available reps (n=%d); '
                       'positive rho means the latent metric tracks generation '
                       'difficulty in the expected direction.' % len(reps_with_jsd)}
    (out / 'latent_stats.json').write_text(json.dumps(payload, indent=2))

    write_markdown(out / 'latent_stats.md', reps_present, results, rank_report, len(reps_with_jsd))
    make_figure(out / 'latent_stats.png', reps_present, results)
    print(f'\nWrote {out/"latent_stats.json"}, latent_stats.md, latent_stats.png')


def write_markdown(path, reps, results, rank_report, n_jsd):
    rows = [
        ('Intrinsic dim (TwoNN) ↓', 'intrinsic_dim_twonn', '{:.2f}'),
        ('PCA participation ratio ↓', 'pca_participation_ratio', '{:.2f}'),
        ('#PCs for 95% var ↓', 'pca_n_comp_95', '{:.0f}'),
        ('Non-Gaussianity |kurtosis| ↓', 'nongauss_excess_kurtosis', '{:.3f}'),
        ('Non-Gaussianity |skew| ↓', 'nongauss_abs_skew', '{:.3f}'),
        ('KS distance to N(0,1) ↓', 'nongauss_ks_to_normal', '{:.3f}'),
        ('NN-distance CV (clumpiness) ↓', 'nn_dist_cv', '{:.3f}'),
    ]
    lines = ['# Latent diffusability (training-free)\n',
             'Scalar geometry of the per-shape diffusion latents (train split). '
             'Lower = a simpler distribution for the small DDPM to learn. '
             'Values are subsample mean ± std (frac=0.8).\n',
             '| Metric | ' + ' | '.join(reps) + ' |',
             '|---|' + '---|' * len(reps)]
    for label, key, fmt in rows:
        cells = []
        for r in reps:
            mean, std = results[r]['subsample_mean_std'][key]
            cells.append(f'{fmt.format(mean)} ± {fmt.format(std)}')
        lines.append(f'| {label} | ' + ' | '.join(cells) + ' |')

    # generation reference row
    jsd_cells = []
    for r in reps:
        v = results[r]['gen_jsd']
        jsd_cells.append('—' if v is None else f'{v:.4f}')
    lines.append('| **Measured generation JSD ↓** | ' + ' | '.join(jsd_cells) + ' |')

    if any('codebook' in results[r] for r in reps):
        cb = []
        for r in reps:
            c = results[r].get('codebook')
            cb.append('—' if c is None else f'{c["codebook_frac"]*100:.0f}% / H={c["codebook_entropy_norm"]:.2f}')
        lines.append('| Codebook used / entropy | ' + ' | '.join(cb) + ' |')

    if rank_report:
        lines += ['', f'## Rank agreement with generation JSD (n={n_jsd})', '',
                  'Spearman ρ between each latent metric and the measured JSD across the '
                  'representations. ρ ≈ +1 means the metric orders the representations the '
                  'same way generation difficulty does (the predictor works).', '',
                  '| Latent metric | ρ vs JSD |', '|---|---|']
        for label, key, _ in rows:
            if key in rank_report:
                lines.append(f'| {label} | {rank_report[key]:+.2f} |')
        lines += ['', '_n=%d representations — read as direction of evidence, not a '
                  'significance test._' % n_jsd]

    path.write_text('\n'.join(lines) + '\n')


def make_figure(path, reps, results):
    panels = [
        ('Intrinsic dim (TwoNN)', 'intrinsic_dim_twonn'),
        ('PCA participation ratio', 'pca_participation_ratio'),
        ('Non-Gaussianity |kurtosis|', 'nongauss_excess_kurtosis'),
        ('NN-distance CV', 'nn_dist_cv'),
    ]
    colors = {'tsdf': '#d9622b', 'occupancy': '#3b6fb0', 'triplane': '#4a9d5b'}
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.4))
    for ax, (title, key) in zip(axes, panels):
        means = [results[r]['subsample_mean_std'][key][0] for r in reps]
        stds = [results[r]['subsample_mean_std'][key][1] for r in reps]
        ax.bar(reps, means, yerr=stds, capsize=4,
               color=[colors.get(r, 'gray') for r in reps], alpha=0.85)
        ax.set_title(title, fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        ax.tick_params(axis='x', labelrotation=15)
    plt.suptitle('Latent diffusability — lower means easier for the DDPM '
                 '(subsample mean ± std)', y=1.04, fontsize=11)
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    main()
