"""
make_diffusability_report.py — synthesis of Ideas 1+2+3.

Reads whatever experiment outputs exist and assembles a single narrative:
  - results/diffusability/latent_stats.json   (Idea 2: training-free predictor)
  - results/robustness/noise_robustness.json  (Idea 1: off-manifold robustness)
  - results/truncation/sweep.json             (Idea 3: sharpness knob)
  - results/<rep>/metrics.json                (measured generation quality)

It builds:
  - results/diffusability/REPORT.md   (one table tying latent geometry +
    decoder robustness to measured generation quality, + the truncation trend)
  - results/diffusability/summary.png (predictors vs generation JSD)

Run this AFTER the experiments. Any missing input is skipped gracefully.

Usage:  python make_diffusability_report.py
"""

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPS = ('tsdf', 'occupancy', 'triplane')
OUT = Path('results/diffusability')


def load_json(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def gen_metrics(rep):
    m = load_json(Path('results') / rep / 'metrics.json')
    if not m:
        return None
    g = m['generation']
    return {'jsd': g['jsd']['mean'], 'mmd': g['mmd']['mean'], 'cov': g['cov']['mean'],
            'recon_iou': m['reconstruction']['iou']}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    latent = load_json(OUT / 'latent_stats.json')
    robust = load_json('results/robustness/noise_robustness.json')
    sweep = load_json('results/truncation/sweep.json')
    gen = {r: gen_metrics(r) for r in REPS}

    robust_by_rep = {r['representation']: r for r in robust} if robust else {}

    lines = ['# Diffusability: why the best reconstructor is not the best generator\n',
             'A single table linking (a) the geometry of the latent set the DDPM must '
             'learn and (b) the decoder\'s robustness to latent error, against the '
             'measured generation quality. The thesis: generation tracks '
             '**latent simplicity + decoder robustness**, not clean reconstruction.\n']

    # ── master table ──
    header = '| Representation | ' + ' | '.join(REPS) + ' |'
    sep = '|---|' + '---|' * len(REPS)
    lines += [header, sep]

    def row(label, fn):
        return '| ' + label + ' | ' + ' | '.join(fn(r) for r in REPS) + ' |'

    def lat(r, key, fmt='{:.2f}'):
        if not latent or r not in latent['reps']:
            return '—'
        return fmt.format(latent['reps'][r]['point_estimate'][key])

    def rob(r, key, fmt='{:.3f}'):
        e = robust_by_rep.get(r)
        if not e:
            return '—'
        if key == 'clean_iou':
            return fmt.format(e['iou_mean'][0])
        if key == 'sigma50':
            return fmt.format(e['sigma50_iou'])
        if key == 'op_sigma':
            op = e.get('operating_sigma')
            return fmt.format(op['sigma_eff']) if op else '—'
        return '—'

    def gm(r, key, fmt='{:.4f}'):
        return fmt.format(gen[r][key]) if gen[r] else '—'

    lines += [
        row('Latent intrinsic dim (TwoNN) ↓', lambda r: lat(r, 'intrinsic_dim_twonn')),
        row('Latent participation ratio ↓', lambda r: lat(r, 'pca_participation_ratio')),
        row('Latent non-Gaussianity |kurt| ↓', lambda r: lat(r, 'nongauss_excess_kurtosis', '{:.3f}')),
        row('Latent NN-dist CV ↓', lambda r: lat(r, 'nn_dist_cv', '{:.3f}')),
        row('Decoder clean IoU (sigma=0)', lambda r: rob(r, 'clean_iou')),
        row('Decoder robustness sigma50 ↑', lambda r: rob(r, 'sigma50')),
        row('Est. operating sigma', lambda r: rob(r, 'op_sigma')),
        row('**Generation JSD ↓ (measured)**', lambda r: gm(r, 'jsd')),
        row('Generation MMD ↓ (measured)', lambda r: gm(r, 'mmd')),
        row('Reconstruction IoU ↑ (measured)', lambda r: gm(r, 'recon_iou')),
    ]

    # ── rank agreement (from idea 2) ──
    if latent and latent.get('rank_corr_with_gen_jsd'):
        lines += ['', '## Predictor rank-agreement with generation JSD', '',
                  'Spearman ρ across representations (positive ρ = the predictor '
                  'orders reps the same way generation difficulty does).', '',
                  '| Predictor | ρ vs JSD |', '|---|---|']
        for k, v in latent['rank_corr_with_gen_jsd'].items():
            lines.append(f'| {k} | {v:+.2f} |')

    # ── truncation trend (idea 3) ──
    if sweep:
        lines += ['', '## Truncation sweep (sharpness knob)', '',
                  'Generation JSD as the TSDF field sharpens toward binary '
                  '(smaller tau). Monotone decrease ⇒ sharpness, not "occupancy", '
                  'drives generability.', '',
                  '| tau | gen JSD ↓ | recon IoU ↑ |', '|---|---|---|']
        for e in sweep:
            lines.append(f'| {e["tau"]} | {e["gen_jsd_mean"]:.4f} | {e["recon_iou"]:.4f} |')

    (OUT / 'REPORT.md').write_text('\n'.join(lines) + '\n')

    # ── summary figure: predictors vs generation JSD ──
    make_summary_fig(latent, robust_by_rep, sweep, gen)
    print(f'Wrote {OUT/"REPORT.md"}'
          + (' and summary.png' if (latent or robust or sweep) else ''))


def make_summary_fig(latent, robust_by_rep, sweep, gen):
    colors = {'tsdf': '#d9622b', 'occupancy': '#3b6fb0', 'triplane': '#4a9d5b'}
    panels = []
    if latent:
        panels.append(('intrinsic dim',
                       lambda r: (latent['reps'][r]['point_estimate']['intrinsic_dim_twonn']
                                  if r in latent['reps'] else None)))
    if robust_by_rep:
        panels.append(('robustness sigma50', lambda r: robust_by_rep[r]['sigma50_iou']
                       if r in robust_by_rep else None))
    if not panels:
        return
    have_jsd = [r for r in REPS if gen.get(r)]
    if len(have_jsd) < 2:
        return

    n = len(panels) + (1 if sweep else 0)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, (name, fn) in zip(axes, panels):
        for r in have_jsd:
            x = fn(r)
            if x is None:
                continue
            ax.scatter(x, gen[r]['jsd'], s=90, color=colors.get(r, 'gray'), label=r)
            ax.annotate(r, (x, gen[r]['jsd']), fontsize=8,
                        xytext=(4, 4), textcoords='offset points')
        ax.set_xlabel(name + '  (predictor)')
        ax.set_ylabel('measured generation JSD ↓')
        ax.set_title(f'{name} vs generation quality')
        ax.grid(alpha=0.3)
    if sweep:
        ax = axes[-1]
        taus = [e['tau'] for e in sweep]
        ax.errorbar(taus, [e['gen_jsd_mean'] for e in sweep],
                    yerr=[e['gen_jsd_std'] for e in sweep], marker='o',
                    capsize=3, color='#d9622b')
        ax.set_xscale('log')
        ax.set_xlabel('TSDF truncation tau (← sharper)')
        ax.set_ylabel('generation JSD ↓')
        ax.set_title('sharpness knob')
        ax.grid(alpha=0.3)
    plt.suptitle('Training-free predictors and decoder robustness track generation quality',
                 y=1.04)
    plt.tight_layout()
    plt.savefig(OUT / 'summary.png', dpi=130, bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    main()
