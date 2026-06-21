# Diffusability study — run guide (Ideas 1 + 2 + 3)

Follow-up to *"Does Representation Matter?"*. Instead of one more bake-off, this
explains the paper's surprise — **the best reconstructor (TSDF) is not the best
generator (occupancy)** — and turns it into a predictive, mechanistic story.

| # | Experiment | Script | Needs | Cost |
|---|---|---|---|---|
| 2 | Training-free latent **diffusability predictor** | `analyze_latents.py` | saved latents only | ~1 min, CPU |
| 1 | Decoder **off-manifold robustness** curves | `noise_robustness.py` | VQ-VAE ckpts (diffusion ckpts optional) | ~10–30 min, 1 GPU |
| 3 | TSDF **truncation sweep** (sharpness knob) | `truncation_sweep.py` | retrains from scratch | hours, 1 GPU |
| – | Synthesis report | `make_diffusability_report.py` | outputs of 1/2/3 | seconds |

The thesis tested across all three: **generation quality tracks latent simplicity
+ decoder robustness, not clean reconstruction.**

---

## 0. Files to sync to the GPU box

Copy these **new** files into the project root (next to `tsdf_modelnet40.py`):

```
ablation_common.py            # shared models + metric helpers (import-only, no side effects)
analyze_latents.py            # Idea 2
noise_robustness.py           # Idea 1
truncation_sweep.py           # Idea 3
make_diffusability_report.py  # synthesis
```

I did **not** modify any of your existing files (`tsdf/occupancy/triplane_modelnet40.py`,
`eval_generation.py`, `eval_recon_paired.py`, `make_comparison.py`). The new code
reuses the checkpoints those scripts already save. No new dependencies — everything
is covered by your current `requirements.txt`.

> **Heads-up about this laptop:** the latents synced here are almost all zero-byte
> placeholders (`occ_64`/`triplane_64` are 100% empty, `tsdf_64` has 335/791), and
> no `*.pt` checkpoints came across. So these scripts must run on the **GPU box**
> where the real latents + checkpoints live. The loaders skip empty files defensively,
> but Idea 1/3 need the real checkpoints.

### Prerequisite check (on the GPU box)
```bash
ls -la results/{tsdf,occupancy,triplane}/checkpoints/vqvae/vqvae_final.pt
ls -la results/{tsdf,occupancy,triplane}/checkpoints/diffusion/unet_final.pt
```
- All present → Ideas 1 & 2 run with **no retraining**.
- Missing → re-run the original `*_modelnet40.py` once per representation to regenerate
  them (they save automatically at the end of each stage).

---

## 1. Idea 2 — training-free predictor (run this first, it's nearly free)

```bash
python analyze_latents.py                     # all three reps
python analyze_latents.py --with_codebook     # also codebook usage (needs VQ-VAE ckpts)
```
Reads `data_modelnet/latents/{tsdf_64,occ_64,triplane_64}` and computes, per rep:
intrinsic dimension (TwoNN), PCA participation ratio, non-Gaussianity (whitened
kurtosis / skew / KS-to-normal), nearest-neighbour clumpiness — each with a
subsample CI — then lines them up against the measured generation JSD.

**Outputs:** `results/diffusability/latent_stats.{json,md,png}`
**Expected story:** occupancy's latent set should be lower-dimensional / more
Gaussian / less clumpy than TSDF's → easier for the small DDPM → matches its better
generation. (Sanity-checked locally on the 335 good TSDF latents: intrinsic dim
≈16/512, runs end-to-end.)

---

## 2. Idea 1 — decoder off-manifold robustness (the mechanism figure)

```bash
python noise_robustness.py                    # all reps, full sweep
# lighter / faster:
python noise_robustness.py --n_test 60 --n_chamfer 20 --n_draws 2
# skip the operating-sigma estimate (no diffusion ckpt needed then):
python noise_robustness.py --no_operating_sigma
```
Encodes the 100 test shapes, perturbs each latent by Gaussian noise of increasing
`sigma` **in the DDPM's normalized latent space**, decodes, and measures how fast
IoU/Chamfer degrade. Reports `sigma50` (the IoU half-life) and, if the diffusion
checkpoint is present, marks the estimated **operating sigma** (gap between
DDIM-sampled latents and the training-latent manifold).

**Outputs:** `results/robustness/noise_robustness.{json,md,png}`
**Expected story:** curves **cross** — TSDF wins at `sigma=0` (reconstruction) but
occupancy overtakes as `sigma` grows (the generation regime). Higher `sigma50` =
more robust = better generator. *(Triplane is the slowest because its decoder
queries the full 64³ grid; reduce `--n_test`/`--batch` if needed.)*

---

## 3. Idea 3 — truncation sweep (retrains; the expensive one)

```bash
# default REDUCED budget (40k+40k per tau) — affordable end-to-end:
python truncation_sweep.py --taus 1.0 2.0 3.0 5.0

# paper-matched budget (100k+100k per tau) — much slower, directly comparable:
python truncation_sweep.py --taus 1.0 2.0 3.0 5.0 --vqvae_steps 100000 --diff_steps 100000
```
For each truncation `tau` it runs the full controlled pipeline (shared
encoder/VQ/latent/UNet/DDPM) on a TSDF target built at that `tau`. Small `tau` =
sharper field (toward binary); the zero-crossing surface is `tau`-invariant so the
test reference is identical across `tau` (clean comparison). Resumable: each `tau`
is appended to `sweep.json` and skipped if already done; per-`tau` checkpoints are
saved under `results/truncation/tau_*/`.

**Outputs:** `results/truncation/sweep.{json,md,png}`
**Expected story:** if generation JSD/MMD fall monotonically as `tau` shrinks toward
the occupancy line, **field sharpness — not "occupancy" — drives generability.**
**Cost:** roughly one training run per `tau`. Start with 2–3 taus at reduced budget
to confirm the trend before committing to the full grid.

---

## 4. Synthesis

```bash
python make_diffusability_report.py
```
Combines whatever exists (Ideas 1/2/3 + your `results/<rep>/metrics.json`) into one
master table + figure linking the predictors and robustness to measured generation
quality.

**Outputs:** `results/diffusability/REPORT.md`, `results/diffusability/summary.png`

---

## Recommended order on the GPU box
```bash
python analyze_latents.py --with_codebook          # Idea 2  (~1 min)
python noise_robustness.py                          # Idea 1  (~10–30 min)
python truncation_sweep.py --taus 2.0 3.0 5.0       # Idea 3  (confirm trend first)
python truncation_sweep.py --taus 1.0               # add the sharp end
python make_diffusability_report.py                 # synthesis
```
Then sync `results/diffusability/`, `results/robustness/`, `results/truncation/`
back to write up. Ideas 1 + 2 alone already give you the explanation + a
training-free predictor — a real contribution beyond the original ablation; Idea 3
is the confirming knob if compute allows.
