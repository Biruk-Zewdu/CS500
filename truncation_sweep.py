"""
truncation_sweep.py — Idea 3: turn the categorical comparison into a CONTINUOUS knob.

Question
--------
Occupancy (binary target) generates better than TSDF (continuous target). Is that
because of "occupancy" specifically, or simply because a SHARPER field induces an
easier latent distribution? The TSDF truncation band controls exactly this: the
field is clip(sdf, -tau, tau)/tau, so small tau -> steep transition near the
surface (approaching a binary sign field), large tau -> smooth gradient. Sweeping
tau from large to small interpolates "smooth TSDF" -> "almost binary", with the
occupancy run as the binary limit.

If generation metrics improve monotonically as tau shrinks, the driver is field
SHARPNESS, not occupancy per se — a much stronger, mechanistic claim than the
original three-point bake-off.

What this does (RETRAINS, this is the expensive experiment)
-----------------------------------------------------------
For each tau it runs the full controlled pipeline with the SHARED architecture
(encoder / VQ / 8x4^3 latent / 3D-UNet / DDPM / DDIM all identical to the paper):
  1. build the TSDF target at this tau (zero-crossing is tau-invariant, so the GT
     surface and the test reference are identical across tau — clean comparison),
  2. train the VQ-VAE (surface-weighted L1, same hyperparameters),
  3. extract latents + normalization stats,
  4. train the diffusion U-Net,
  5. evaluate reconstruction (IoU/Chamfer) and generation (MMD/COV/JSD, K sets).
Per-tau checkpoints and an incrementally-updated sweep.json let you resume.

Compute note
------------
Each tau is a full training run. Defaults use a REDUCED budget (40k+40k) so the
whole sweep is affordable; pass --vqvae_steps 100000 --diff_steps 100000 to match
the paper's budget exactly (much slower). The tau=3.0 arm reproduces the TSDF
baseline; occupancy's published JSD is overlaid as the binary limit.

Outputs: results/truncation/sweep.{json,md,png}, results/truncation/tau_*/...

Usage
-----
    python truncation_sweep.py                                   # default sweep
    python truncation_sweep.py --taus 1.0 2.0 3.0 5.0
    python truncation_sweep.py --vqvae_steps 100000 --diff_steps 100000   # paper budget
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import Dataset, DataLoader, TensorDataset
from scipy.ndimage import distance_transform_edt
from tqdm.auto import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import ablation_common as C


# ── TSDF target at a chosen truncation ──────────────────────────────────────
def voxel_to_tsdf(voxel, tau):
    occ = voxel.astype(bool)
    do = distance_transform_edt(~occ).astype(np.float32)
    di = distance_transform_edt(occ).astype(np.float32)
    sdf = np.where(occ, -di, do)
    return (np.clip(sdf, -tau, tau) / tau).astype(np.float32)


def build_tsdf_arrays(ids, tau, data_root):
    """Precompute TSDF fields (in RAM) for the given shape ids at this tau."""
    vdir = data_root / 'processed' / 'voxel_64'
    arrs, kept = [], []
    for sid in ids:
        p = vdir / f'{sid}.npy'
        if not p.exists():
            continue
        arrs.append(voxel_to_tsdf(np.load(str(p)), tau))
        kept.append(sid)
    return arrs, kept


class TSDFArrayDataset(Dataset):
    def __init__(self, arrays, augment):
        self.arrays = arrays
        self.augment = augment

    def __len__(self):
        return len(self.arrays)

    def __getitem__(self, i):
        import random
        arr = self.arrays[i]
        if self.augment:
            axes = random.choice([(0, 1), (0, 2), (1, 2)])
            arr = np.rot90(arr, k=random.randint(1, 3), axes=axes).copy()
        return torch.from_numpy(arr).unsqueeze(0)


# ── stage 1: VQ-VAE (TSDF decoder, surface-weighted L1) ─────────────────────
def train_vqvae(train_arrays, steps, device, tag):
    ds = TSDFArrayDataset(train_arrays, augment=True)
    # num_workers=2: the dataset (TSDF arrays) lives in RAM, so each worker copies
    # it — keep the count low to bound memory; rot90 augmentation is cheap.
    loader = DataLoader(ds, batch_size=16, shuffle=True, num_workers=2,
                        pin_memory=True, drop_last=True)
    vqvae = C.VQVAE('tsdf').to(device)
    vqvae.train()
    opt = torch.optim.AdamW(vqvae.parameters(), lr=1e-4)
    scaler = GradScaler(enabled=(device.type == 'cuda'))
    warmup = 1000

    def lr_lambda(s):
        if s < warmup:
            return s / max(1, warmup)
        p = (s - warmup) / max(1, steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * p))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    it = iter(loader)
    step = 0
    with tqdm(total=steps, desc=f'[{tag}] VQ-VAE') as pbar:
        while step < steps:
            try:
                x = next(it)
            except StopIteration:
                it = iter(loader); x = next(it)
            x = x.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with autocast(enabled=(device.type == 'cuda')):
                recon, vqo, _ = vqvae(x)
                w = 1.0 + 9.0 * (x.abs() < 0.3).float()
                l_recon = (F.l1_loss(recon, x, reduction='none') * w).mean()
                loss = l_recon + 0.25 * vqo.commit_loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(vqvae.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            step += 1; pbar.update(1)
            if step % 500 == 0:
                pbar.set_postfix(recon=f'{l_recon.item():.4f}', usage=f'{vqo.usage*100:.0f}%')
    vqvae.train(False)
    return vqvae


@torch.no_grad()
def extract_latents(vqvae, train_arrays, device):
    zs = []
    for s in range(0, len(train_arrays), 16):
        batch = train_arrays[s:s + 16]
        x = torch.from_numpy(np.stack(batch)).unsqueeze(1).to(device)
        zs.append(vqvae.encode(x).cpu().float().numpy())
    Z = np.concatenate(zs, 0)
    return Z, float(Z.mean()), float(Z.std())


# ── stage 2: diffusion U-Net ────────────────────────────────────────────────
def train_diffusion(Z, mean, std, steps, device, tag):
    Zn = (Z - mean) / (std + 1e-8)
    loader = DataLoader(TensorDataset(torch.from_numpy(Zn).float()),
                        batch_size=16, shuffle=True, num_workers=2, drop_last=True)
    ddpm = C.DDPM(T=1000).to(device)
    unet = C.UNet3D(in_ch=8).to(device)
    unet.train()
    opt = torch.optim.AdamW(unet.parameters(), lr=2e-4)
    scaler = GradScaler(enabled=(device.type == 'cuda'))
    it = iter(loader)
    step = 0
    with tqdm(total=steps, desc=f'[{tag}] diffusion') as pbar:
        while step < steps:
            try:
                (x0,) = next(it)
            except StopIteration:
                it = iter(loader); (x0,) = next(it)
            x0 = x0.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with autocast(enabled=(device.type == 'cuda')):
                loss = ddpm.p_loss(unet, x0)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            step += 1; pbar.update(1)
            if step % 500 == 0:
                pbar.set_postfix(loss=f'{loss.item():.5f}')
    unet.train(False)
    return ddpm, unet


# ── evaluation (reuses the shared metric helpers / protocol) ────────────────
@torch.no_grad()
def evaluate(vqvae, ddpm, unet, mean, std, test_ids, test_arrays, device, args):
    rep = 'tsdf'
    # reconstruction
    recon_iou, recon_cd = [], []
    for arr, sid in zip(test_arrays, test_ids):
        x = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)
        field = vqvae.decode(vqvae.encode(x))[0, 0].cpu().float().numpy()
        recon_iou.append(C.iou_grid(C.field_to_occ(field, rep), C.gt_voxel(sid)))
        pp = C.field_to_pc(field, rep, seed=1000)
        gp = C.field_to_pc(arr, rep, seed=1000)
        if pp is not None and gp is not None:
            recon_cd.append(C.chamfer_np(pp, gp, device))

    # generation reference (tau-invariant zero-crossing surface)
    ref_pcs, ref_stack, ref_hist = C.build_reference(rep, test_ids, device,
                                                     n_points=args.n_points)
    sampler = C.DDIMSampler(ddpm, steps=50)
    mmd, cov, jsd = [], [], []
    for k in range(args.k_sets):
        gen_pcs, done = [], 0
        while done < args.n_gen:
            b = min(64, args.n_gen - done)
            z = sampler.sample(unet, (b, 8, 4, 4, 4), device) * std + mean
            field = vqvae.decode(z)
            for j in range(b):
                pc = C.field_to_pc(field[j, 0].cpu().float().numpy(), rep, n=args.n_points)
                if pc is not None:
                    gen_pcs.append(pc)
            done += b
        m = C.compute_gen_metrics(gen_pcs, ref_stack, ref_hist, device)
        mmd.append(m['mmd']); cov.append(m['cov']); jsd.append(m['jsd'])
    return {
        'recon_iou': float(np.mean(recon_iou)),
        'recon_chamfer': float(np.mean(recon_cd)) if recon_cd else float('nan'),
        'gen_mmd_mean': float(np.mean(mmd)), 'gen_mmd_std': float(np.std(mmd)),
        'gen_cov_mean': float(np.mean(cov)), 'gen_cov_std': float(np.std(cov)),
        'gen_jsd_mean': float(np.mean(jsd)), 'gen_jsd_std': float(np.std(jsd)),
    }


def occ_baseline_jsd():
    p = Path('results/occupancy/metrics.json')
    if p.exists():
        try:
            return float(json.loads(p.read_text())['generation']['jsd']['mean'])
        except Exception:
            return None
    return None


def make_figure(path, sweep):
    taus = [e['tau'] for e in sweep]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    specs = [('gen_jsd', 'Generation JSD ↓', True),
             ('gen_mmd', 'Generation MMD ↓', True),
             ('recon_iou_only', 'Reconstruction IoU ↑', False)]
    for a, (key, title, has_err) in zip(ax, specs):
        if key == 'recon_iou_only':
            y = [e['recon_iou'] for e in sweep]
            a.plot(taus, y, marker='o', color='#d9622b')
        else:
            y = [e[f'{key}_mean'] for e in sweep]
            e_ = [e[f'{key}_std'] for e in sweep]
            a.errorbar(taus, y, yerr=e_, marker='o', capsize=3, color='#d9622b')
            if key == 'gen_jsd':
                ob = occ_baseline_jsd()
                if ob is not None:
                    a.axhline(ob, ls='--', color='#3b6fb0', label='occupancy (binary limit)')
                    a.legend()
        a.set_xscale('log')
        a.set_xlabel('TSDF truncation tau  (← sharper / more binary    smoother →)')
        a.set_title(title); a.grid(alpha=0.3)
    plt.suptitle('TSDF truncation sweep — does a sharper field generate better?', y=1.03)
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches='tight')
    plt.close()


def write_markdown(path, sweep, args):
    lines = ['# TSDF truncation sweep\n',
             f'Reduced budget: VQ-VAE {args.vqvae_steps} steps, diffusion '
             f'{args.diff_steps} steps; generation = {args.k_sets} sets of '
             f'{args.n_gen} shapes. Smaller tau = sharper field (toward binary).\n',
             '| tau | recon IoU ↑ | recon Chamfer ↓ | gen MMD ↓ | gen COV ↑ | gen JSD ↓ |',
             '|---|---|---|---|---|---|']
    for e in sweep:
        lines.append(
            f'| {e["tau"]} | {e["recon_iou"]:.4f} | {e["recon_chamfer"]:.5f} | '
            f'{e["gen_mmd_mean"]:.4f}±{e["gen_mmd_std"]:.4f} | '
            f'{e["gen_cov_mean"]:.4f}±{e["gen_cov_std"]:.4f} | '
            f'{e["gen_jsd_mean"]:.4f}±{e["gen_jsd_std"]:.4f} |')
    ob = occ_baseline_jsd()
    if ob is not None:
        lines.append(f'| occupancy (binary limit) | — | — | — | — | {ob:.4f} |')
    lines += ['', '_If gen JSD/MMD fall as tau shrinks toward the occupancy line, '
              'field sharpness — not "occupancy" — drives generability._']
    path.write_text('\n'.join(lines) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--taus', type=float, nargs='+', default=[1.0, 2.0, 3.0, 5.0])
    ap.add_argument('--vqvae_steps', type=int, default=40000)
    ap.add_argument('--diff_steps', type=int, default=40000)
    ap.add_argument('--n_gen', type=int, default=256)
    ap.add_argument('--k_sets', type=int, default=3)
    ap.add_argument('--n_points', type=int, default=2048)
    ap.add_argument('--data_root', default='data_modelnet')
    ap.add_argument('--out', default='results/truncation')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    device = C.get_device()
    data_root = Path(args.data_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sweep_path = out / 'sweep.json'
    sweep = json.loads(sweep_path.read_text()) if sweep_path.exists() else []
    done_taus = {e['tau'] for e in sweep}

    train_ids = C.list_split_ids('train', data_root)
    test_ids_all = C.list_split_ids('test', data_root)

    for tau in args.taus:
        if tau in done_taus:
            print(f'[tau={tau}] already in sweep.json — skipping')
            continue
        C.set_seed(args.seed)
        tag = f'tau{tau}'
        t0 = time.time()
        print(f'\n===== truncation tau = {tau} =====')

        train_arrays, _ = build_tsdf_arrays(train_ids, tau, data_root)
        test_arrays, test_ids = build_tsdf_arrays(test_ids_all, tau, data_root)
        print(f'[{tag}] train={len(train_arrays)} test={len(test_arrays)} shapes')

        vqvae = train_vqvae(train_arrays, args.vqvae_steps, device, tag)
        Z, mean, std = extract_latents(vqvae, train_arrays, device)
        ddpm, unet = train_diffusion(Z, mean, std, args.diff_steps, device, tag)

        # save per-tau checkpoints (resume / inspection)
        tdir = out / tag
        tdir.mkdir(parents=True, exist_ok=True)
        torch.save(vqvae.state_dict(), str(tdir / 'vqvae.pt'))
        torch.save({'unet': unet.state_dict()}, str(tdir / 'unet.pt'))
        np.save(str(tdir / 'lat_mean.npy'), np.array(mean))
        np.save(str(tdir / 'lat_std.npy'), np.array(std))

        metrics = evaluate(vqvae, ddpm, unet, mean, std, test_ids, test_arrays, device, args)
        metrics['tau'] = tau
        metrics['minutes'] = round((time.time() - t0) / 60, 1)
        sweep.append(metrics)
        sweep.sort(key=lambda e: e['tau'])
        sweep_path.write_text(json.dumps(sweep, indent=2))   # incremental save
        print(f'[{tag}] JSD={metrics["gen_jsd_mean"]:.4f}  IoU={metrics["recon_iou"]:.4f}  '
              f'({metrics["minutes"]} min)')

    if sweep:
        make_figure(out / 'sweep.png', sweep)
        write_markdown(out / 'sweep.md', sweep, args)
    print(f'\nWrote {sweep_path}, sweep.md, sweep.png')


if __name__ == '__main__':
    main()
