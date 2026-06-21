"""
noise_robustness.py — Idea 1: decoder OFF-MANIFOLD robustness curves.

Question
--------
Reconstruction is measured by decoding the *exact* clean latent. But a diffusion
sampler never lands on a true latent — it lands NEAR one. So generation quality
depends on how the decoder behaves on PERTURBED latents, not the clean ones.
Hypothesis: TSDF's thin zero-level-set is precise but brittle (a small latent
error moves the surface a lot), while occupancy's saturating sigmoid is blurry
but robust. That would explain why the best reconstructor is not the best
generator.

What this does (NO retraining — loads the frozen VQ-VAE checkpoints)
-------------------------------------------------------------------
  1. Encodes the test shapes to clean latents z.
  2. Adds isotropic Gaussian noise at increasing sigma in the DDPM's NORMALIZED
     latent space  z' = ((z-mean)/std + sigma*eps)*std + mean,  decodes, and
     measures surface quality vs the ground truth:
        - IoU   (full sweep, all test shapes, several noise draws)
        - Chamfer (subset, surface extraction is the slow part)
  3. Reports a robustness scalar sigma50 = the sigma at which IoU drops to half
     its clean value — and looks for a CROSSOVER (does occupancy overtake TSDF
     as sigma grows?).
  4. (optional, needs the diffusion checkpoint) estimates the EFFECTIVE operating
     sigma the decoder actually sees at generation time, as the gap between
     DDIM-sampled latents and the training-latent manifold, and marks it on the
     curve.

Inputs : results/<rep>/checkpoints/...  (VQ-VAE required, diffusion optional)
         data_modelnet/processed/{tsdf_64,voxel_64}, splits/test.txt
Outputs: results/robustness/noise_robustness.{json,md,png}

Usage
-----
    python noise_robustness.py                      # all reps, default sweep
    python noise_robustness.py --reps tsdf occupancy --n_test 100 --n_chamfer 25
    python noise_robustness.py --no_operating_sigma
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import ablation_common as C


def decode_fields(vqvae, z_batch, rep, bs):
    """Decode (B,8,4,4,4) latents -> list of numpy fields (sigmoid for occupancy)."""
    fields = []
    for s in range(0, z_batch.shape[0], bs):
        chunk = z_batch[s:s + bs]
        out = vqvae.decode_field(chunk)             # applies sigmoid for occupancy
        for j in range(out.shape[0]):
            fields.append(out[j, 0].cpu().float().numpy())
    return fields


def encode_test(vqvae, rep, ids, device):
    """Encode test shapes -> clean latents (N,8,4,4,4) and cache GT voxels."""
    zs, voxels, kept = [], [], []
    for sid in ids:
        field = C.gt_field(sid, rep)                 # encoder input (tsdf or voxel)
        x = torch.from_numpy(field).unsqueeze(0).unsqueeze(0).to(device)
        zs.append(vqvae.encode(x)[0])
        voxels.append(C.gt_voxel(sid))
        kept.append(sid)
    return torch.stack(zs), voxels, kept


def sigma50(sigmas, iou):
    """sigma at which IoU first drops to 50% of its clean (sigma=0) value."""
    iou = np.asarray(iou)
    base = iou[0]
    if base <= 0:
        return float('nan')
    target = 0.5 * base
    for i in range(1, len(sigmas)):
        if iou[i] <= target:
            x0, x1 = sigmas[i - 1], sigmas[i]
            y0, y1 = iou[i - 1], iou[i]
            if y0 == y1:
                return float(x1)
            return float(x0 + (x1 - x0) * (y0 - target) / (y0 - y1))
    return float('inf')                              # never dropped to half in range


def operating_sigma(rep, vqvae, device, n_gen=256, bs=64):
    """Effective per-dim perturbation the decoder sees at generation time.
    Proxy: gap between DDIM-sampled latents and the nearest TRAINING latent,
    measured in normalized space, converted to a per-dimension sigma. Returns
    None if the diffusion checkpoint is absent."""
    unet = C.load_unet(rep, device)
    if unet is None:
        return None
    mean, std = C.load_lat_stats(rep)
    Xtr, _ = C.load_latent_stack(rep)                # training latents (N,8,4,4,4)
    Dtr = ((Xtr.reshape(len(Xtr), -1) - mean) / (std + 1e-8))   # normalized, (N,512)
    Dtr_t = torch.from_numpy(Dtr.astype(np.float32)).to(device)
    D = Dtr.shape[1]

    ddpm = C.DDPM(T=1000).to(device)
    sampler = C.DDIMSampler(ddpm, steps=50)
    gaps = []
    done = 0
    while done < n_gen:
        b = min(bs, n_gen - done)
        z = sampler.sample(unet, (b, 8, 4, 4, 4), device)        # normalized space
        zf = z.reshape(b, -1)
        d = torch.cdist(zf, Dtr_t)                                # (b, N)
        gaps.append(d.min(1).values.cpu().numpy())
        done += b
    gaps = np.concatenate(gaps)
    # E||sigma*eps|| = sigma*sqrt(D)  ->  sigma_eff = mean_gap / sqrt(D)
    return {'manifold_gap_mean': float(gaps.mean()),
            'manifold_gap_std': float(gaps.std()),
            'sigma_eff': float(gaps.mean() / np.sqrt(D))}


def run_rep(rep, args, device):
    vqvae = C.load_vqvae(rep, device)
    mean, std = C.load_lat_stats(rep)
    all_ids = C.list_split_ids('test')
    ids = all_ids[:args.n_test]
    Z, voxels, kept = encode_test(vqvae, rep, ids, device)        # (N,8,4,4,4)
    N = Z.shape[0]
    print(f'[{rep}] encoded {N} test shapes  latent={tuple(Z.shape[1:])}')

    Zn = (Z.reshape(N, -1) - mean) / (std + 1e-8)                 # normalized latents
    sigmas = args.sigmas
    gen = torch.Generator(device=device).manual_seed(args.seed)

    iou_mean, iou_std = [], []
    cd_mean, cd_std = [], []
    n_cd = min(args.n_chamfer, N)

    for sig in sigmas:
        # ---- IoU over all test shapes x n_draws ----
        draw_ious = []
        for d in range(args.n_draws):
            if sig == 0.0 and d > 0:
                break                                            # clean is deterministic
            noise = torch.randn(Zn.shape, generator=gen, device=device) * sig
            Zd = ((Zn + noise) * std + mean).reshape(N, 8, 4, 4, 4)
            fields = decode_fields(vqvae, Zd, rep, args.batch)
            ious = [C.iou_grid(C.field_to_occ(fields[i], rep), voxels[i]) for i in range(N)]
            draw_ious.append(np.mean(ious))
        iou_mean.append(float(np.mean(draw_ious)))
        iou_std.append(float(np.std(draw_ious)))

        # ---- Chamfer over a subset (surface extraction is slow) ----
        noise = torch.randn((n_cd, Zn.shape[1]), generator=gen, device=device) * sig
        Zd = ((Zn[:n_cd] + noise) * std + mean).reshape(n_cd, 8, 4, 4, 4)
        fields = decode_fields(vqvae, Zd, rep, args.batch)
        cds = []
        for i in range(n_cd):
            pp = C.field_to_pc(fields[i], rep, seed=1000 + i)
            gp = C.field_to_pc(C.gt_field(kept[i], rep), rep, seed=1000 + i)
            if pp is not None and gp is not None:
                cds.append(C.chamfer_np(pp, gp, device))
        cd_mean.append(float(np.mean(cds)) if cds else float('nan'))
        cd_std.append(float(np.std(cds)) if cds else float('nan'))
        print(f'[{rep}] sigma={sig:<5}  IoU={iou_mean[-1]:.4f}  Chamfer={cd_mean[-1]:.5f}')

    out = {
        'representation': rep,
        'sigmas': list(sigmas),
        'iou_mean': iou_mean, 'iou_std': iou_std,
        'chamfer_mean': cd_mean, 'chamfer_std': cd_std,
        'sigma50_iou': sigma50(sigmas, iou_mean),
        'n_test': N, 'n_chamfer': n_cd, 'n_draws': args.n_draws,
    }
    if not args.no_operating_sigma:
        op = operating_sigma(rep, vqvae, device)
        out['operating_sigma'] = op
        if op:
            print(f'[{rep}] operating sigma ~ {op["sigma_eff"]:.3f} (manifold-gap proxy)')
    return out


def make_figure(path, results):
    colors = {'tsdf': '#d9622b', 'occupancy': '#3b6fb0', 'triplane': '#4a9d5b'}
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    for r in results:
        c = colors.get(r['representation'], 'gray')
        s = np.array(r['sigmas'])
        ax[0].errorbar(s, r['iou_mean'], yerr=r['iou_std'], marker='o', ms=4,
                       capsize=3, color=c, label=r['representation'])
        cm = np.array(r['chamfer_mean'])
        ax[1].errorbar(s, cm, yerr=r['chamfer_std'], marker='o', ms=4,
                       capsize=3, color=c, label=r['representation'])
        op = r.get('operating_sigma')
        if op:
            for a in ax:
                a.axvline(op['sigma_eff'], color=c, ls=':', lw=1.4, alpha=0.7)
    ax[0].set_title('IoU vs latent-noise sigma  (↑ better)')
    ax[0].set_xlabel('latent noise sigma (normalized space)'); ax[0].set_ylabel('IoU')
    ax[1].set_title('Chamfer vs latent-noise sigma  (↓ better)')
    ax[1].set_xlabel('latent noise sigma (normalized space)'); ax[1].set_ylabel('Chamfer')
    for a in ax:
        a.grid(alpha=0.3); a.legend()
    plt.suptitle('Decoder off-manifold robustness — dotted lines = estimated '
                 'operating sigma at generation time', y=1.03, fontsize=11)
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches='tight')
    plt.close()


def write_markdown(path, results):
    lines = ['# Decoder off-manifold robustness\n',
             'Clean latents are perturbed by Gaussian noise of std `sigma` in the '
             'DDPM normalized latent space, then decoded. A representation that is '
             'precise at sigma=0 but degrades fast is brittle; one that degrades '
             'slowly is robust. The diffusion sampler operates at a nonzero '
             'effective sigma, so robustness — not clean reconstruction — predicts '
             'generation quality.\n',
             '| Representation | clean IoU | sigma50 (IoU half-life) ↑ | est. operating sigma |',
             '|---|---|---|---|']
    for r in results:
        op = r.get('operating_sigma')
        op_s = f'{op["sigma_eff"]:.3f}' if op else '—'
        lines.append(f'| {r["representation"]} | {r["iou_mean"][0]:.4f} | '
                     f'{r["sigma50_iou"]:.3f} | {op_s} |')
    lines += ['', '_Higher sigma50 = more robust to latent error. Compare sigma50 '
              'against the measured generation ranking: the more robust decoder '
              'should generate better even if it reconstructs (sigma=0) worse._']
    path.write_text('\n'.join(lines) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', nargs='+', default=list(C.REPS))
    ap.add_argument('--n_test', type=int, default=100)
    ap.add_argument('--n_chamfer', type=int, default=25)
    ap.add_argument('--n_draws', type=int, default=3)
    ap.add_argument('--sigmas', type=float, nargs='+',
                    default=[0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0])
    ap.add_argument('--batch', type=int, default=32, help='decode batch size')
    ap.add_argument('--no_operating_sigma', action='store_true')
    ap.add_argument('--out', default='results/robustness')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    device = C.get_device()
    C.set_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f'device={device}  reps={args.reps}  sigmas={args.sigmas}')

    results = []
    for rep in args.reps:
        try:
            results.append(run_rep(rep, args, device))
        except FileNotFoundError as e:
            print(f'[{rep}] skipped: {e}')

    (out / 'noise_robustness.json').write_text(json.dumps(results, indent=2))
    if results:
        make_figure(out / 'noise_robustness.png', results)
        write_markdown(out / 'noise_robustness.md', results)
    print(f'\nWrote {out/"noise_robustness.json"}, .md, .png')


if __name__ == '__main__':
    main()
