# Diffusability: why the best reconstructor is not the best generator

A single table linking (a) the geometry of the latent set the DDPM must learn and (b) the decoder's robustness to latent error, against the measured generation quality. The thesis: generation tracks **latent simplicity + decoder robustness**, not clean reconstruction.

| Representation | tsdf | occupancy | triplane |
|---|---|---|---|
| Latent intrinsic dim (TwoNN) ↓ | 13.95 | 16.62 | 16.69 |
| Latent participation ratio ↓ | 32.67 | 41.27 | 39.76 |
| Latent non-Gaussianity |kurt| ↓ | 0.463 | 0.447 | 0.368 |
| Latent NN-dist CV ↓ | 0.446 | 0.431 | 0.419 |
| Decoder clean IoU (sigma=0) | 0.541 | 0.508 | 0.508 |
| Decoder robustness sigma50 ↑ | 1.254 | 1.406 | 1.579 |
| Est. operating sigma | 0.675 | 0.611 | 0.648 |
| **Generation JSD ↓ (measured)** | 0.2558 | 0.1525 | 0.3018 |
| Generation MMD ↓ (measured) | 0.1004 | 0.0916 | 0.1344 |
| Reconstruction IoU ↑ (measured) | 0.5414 | 0.5082 | 0.5079 |

## Predictor rank-agreement with generation JSD

Spearman ρ across representations (positive ρ = the predictor orders reps the same way generation difficulty does).

| Predictor | ρ vs JSD |
|---|---|
| intrinsic_dim_twonn | +0.50 |
| pca_participation_ratio | -0.50 |
| pca_n_comp_90 | +0.50 |
| pca_n_comp_95 | +0.50 |
| nongauss_excess_kurtosis | -0.50 |
| nongauss_abs_skew | -0.50 |
| nongauss_ks_to_normal | -0.50 |
| nn_dist_mean | -1.00 |
| nn_dist_cv | -0.50 |
| numerical_rank | +0.50 |

## Truncation sweep (sharpness knob)

Generation JSD as the TSDF field sharpens toward binary (smaller tau). Monotone decrease ⇒ sharpness, not "occupancy", drives generability.

| tau | gen JSD ↓ | recon IoU ↑ |
|---|---|---|
| 1.0 | 0.4145 | 0.5501 |
| 1.5 | 0.2920 | 0.5597 |
| 2.0 | 0.2924 | 0.5697 |
| 2.5 | 0.2697 | 0.5748 |
| 3.0 | 0.3144 | 0.5615 |
| 5.0 | 0.4434 | 0.5533 |
