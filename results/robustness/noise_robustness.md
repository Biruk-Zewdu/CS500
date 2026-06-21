# Decoder off-manifold robustness

Clean latents are perturbed by Gaussian noise of std `sigma` in the DDPM normalized latent space, then decoded. A representation that is precise at sigma=0 but degrades fast is brittle; one that degrades slowly is robust. The diffusion sampler operates at a nonzero effective sigma, so robustness — not clean reconstruction — predicts generation quality.

| Representation | clean IoU | sigma50 (IoU half-life) ↑ | est. operating sigma |
|---|---|---|---|
| tsdf | 0.5414 | 1.254 | 0.675 |
| occupancy | 0.5082 | 1.406 | 0.611 |
| triplane | 0.5079 | 1.579 | 0.648 |

_Higher sigma50 = more robust to latent error. Compare sigma50 against the measured generation ranking: the more robust decoder should generate better even if it reconstructs (sigma=0) worse._
