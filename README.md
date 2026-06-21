# CS500

**Does Representation Matter? A controlled ablation of TSDF, occupancy, and triplane backends for latent diffusion.**

We hold an SDFusion-style two-stage pipeline fixed (encoder, VQ codebook, the
8×4×4×4 latent, the 3D-UNet diffusion model, and the training budget) and change
only the 3D shape representation, on ModelNet40 chairs at 64³. We find that the
best reconstructor (TSDF) is **not** the best generator (occupancy), and we
explain why: it comes down to how tolerant each decoder is to small errors in the
latent, which is the regime a diffusion sampler always works in.

## Pipeline scripts (each is self-contained)

| File | Purpose |
|---|---|
| `tsdf_modelnet40.py` | TSDF variant: download → voxelise → train VQ-VAE → train diffusion → evaluate |
| `occupancy_modelnet40.py` | Occupancy variant |
| `triplane_modelnet40.py` | Triplane variant |
| `eval_generation.py` | Generation metrics (MMD / Coverage / JSD) from saved checkpoints |
| `eval_recon_paired.py` | Paired per-shape reconstruction (TSDF vs occupancy) |
| `make_comparison.py` | Side-by-side comparison tables and figures |

## Follow-up analysis (the "diffusability" study)

| File | Purpose |
|---|---|
| `ablation_common.py` | Shared model definitions + metric helpers |
| `analyze_latents.py` | Training-free latent-geometry predictor |
| `noise_robustness.py` | Decoder off-manifold robustness curves |
| `truncation_sweep.py` | TSDF truncation sweep (sharpness knob) |
| `make_diffusability_report.py` | Synthesis report |

See `RUN_diffusability.md` for how to run the follow-up experiments.

## Reproduce

```bash
pip install -r requirements.txt
python tsdf_modelnet40.py          # one per representation
python occupancy_modelnet40.py
python triplane_modelnet40.py
python eval_generation.py --rep tsdf
```

The dataset, model checkpoints, and verbose logs are not tracked in this
repository (see `.gitignore`); the scripts download and regenerate them.
Hardware used: a single NVIDIA RTX 4090, PyTorch 2.5.1 (CUDA 12.4).
