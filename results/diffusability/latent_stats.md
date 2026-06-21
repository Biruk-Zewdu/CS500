# Latent diffusability (training-free)

Scalar geometry of the per-shape diffusion latents (train split). Lower = a simpler distribution for the small DDPM to learn. Values are subsample mean ± std (frac=0.8).

| Metric | tsdf | occupancy | triplane |
|---|---|---|---|
| Intrinsic dim (TwoNN) ↓ | 14.23 ± 0.87 | 16.59 ± 0.97 | 16.90 ± 0.95 |
| PCA participation ratio ↓ | 32.37 ± 0.36 | 40.76 ± 0.44 | 39.33 ± 0.46 |
| #PCs for 95% var ↓ | 177 ± 1 | 198 ± 1 | 202 ± 1 |
| Non-Gaussianity |kurtosis| ↓ | 0.443 ± 0.020 | 0.431 ± 0.017 | 0.382 ± 0.016 |
| Non-Gaussianity |skew| ↓ | 0.102 ± 0.003 | 0.101 ± 0.003 | 0.099 ± 0.003 |
| KS distance to N(0,1) ↓ | 0.032 ± 0.001 | 0.032 ± 0.001 | 0.031 ± 0.001 |
| NN-distance CV (clumpiness) ↓ | 0.420 ± 0.014 | 0.404 ± 0.014 | 0.392 ± 0.015 |
| **Measured generation JSD ↓** | 0.2558 | 0.1525 | 0.3018 |
| Codebook used / entropy | 100% / H=0.89 | 100% / H=0.89 | 100% / H=0.89 |

## Rank agreement with generation JSD (n=3)

Spearman ρ between each latent metric and the measured JSD across the representations. ρ ≈ +1 means the metric orders the representations the same way generation difficulty does (the predictor works).

| Latent metric | ρ vs JSD |
|---|---|
| Intrinsic dim (TwoNN) ↓ | +0.50 |
| PCA participation ratio ↓ | -0.50 |
| #PCs for 95% var ↓ | +0.50 |
| Non-Gaussianity |kurtosis| ↓ | -0.50 |
| Non-Gaussianity |skew| ↓ | -0.50 |
| KS distance to N(0,1) ↓ | -0.50 |
| NN-distance CV (clumpiness) ↓ | -0.50 |

_n=3 representations — read as direction of evidence, not a significance test._
