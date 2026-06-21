# Paired Per-Shape Reconstruction — TSDF vs Occupancy

Same 100 test chairs run through both frozen VQ-VAE checkpoints (no retraining),
matched by shape ID. Paired comparison removes between-shape variance.

### IoU ↑  (paired, n=100)

| | mean ± std (over shapes) |
|---|---|
| TSDF | 0.54144 ± 0.17782 |
| Occupancy | 0.50821 ± 0.18092 |
| **Δ (TSDF − OCC)** | **+0.03323 ± 0.04725** |

- TSDF wins on **81%** of the 100 chairs
- Paired t-test p = 2.66e-10 · Wilcoxon signed-rank p = 2.62e-10 → **significant** at α=0.05
- Effect size Cohen's d_z = +0.703
- Better model: **TSDF**

### Chamfer ↓  (paired, n=100)

| | mean ± std (over shapes) |
|---|---|
| TSDF | 0.04457 ± 0.00699 |
| Occupancy | 0.04687 ± 0.00671 |
| **Δ (TSDF − OCC)** | **-0.00230 ± 0.00311** |

- TSDF wins on **82%** of the 100 chairs
- Paired t-test p = 4.89e-11 · Wilcoxon signed-rank p = 2.01e-10 → **significant** at α=0.05
- Effect size Cohen's d_z = -0.738
- Better model: **TSDF**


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
