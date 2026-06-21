# 3D Representation Ablation — TSDF vs Occupancy vs Triplane

Same encoder, VQ bottleneck, 8×4×4×4 diffusion latent, 3D-UNet diffusion, and
training budget (100k + 100k steps, ModelNet40 chairs at 64³). Only the
representation-specific decoder/target differs. Triplane (Option A) decodes the
shared latent via three 2D feature planes + an MLP and is supervised with the
**same TSDF target** as the TSDF baseline.

| Metric | TSDF | Occupancy | Triplane | Winner |
|---|---|---|---|---|
| Reconstruction Chamfer ↓ | **0.04465** | 0.04696 | 0.05347 | TSDF |
| Reconstruction IoU ↑ | **0.5414** | 0.5082 | 0.5079 | TSDF |
| Generation MMD ↓ | 0.1004 ± 0.0014 | **0.0916 ± 0.0007** | 0.1344 ± 0.0006 | Occupancy |
| Generation Coverage ↑ | 0.4733 ± 0.0249 | **0.6267 ± 0.0368** | 0.5600 ± 0.0374 | Occupancy |
| Generation JSD ↓ | 0.2558 ± 0.0056 | **0.1525 ± 0.0112** | 0.3018 ± 0.0079 | Occupancy |
| Params VQ/UNet (M) | 9.89/7.14 | 9.89/7.14 | 5.09/7.14 | — |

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
