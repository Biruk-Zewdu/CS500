# TSDF truncation sweep

Reduced budget: VQ-VAE 40000 steps, diffusion 40000 steps; generation = 3 sets of 256 shapes. Smaller tau = sharper field (toward binary).

| tau | recon IoU ↑ | recon Chamfer ↓ | gen MMD ↓ | gen COV ↑ | gen JSD ↓ |
|---|---|---|---|---|---|
| 1.0 | 0.5501 | 0.05650 | 0.1486±0.0017 | 0.6000±0.0327 | 0.4145±0.0076 |
| 1.5 | 0.5597 | 0.04842 | 0.1243±0.0017 | 0.6100±0.0216 | 0.2920±0.0059 |
| 2.0 | 0.5697 | 0.04570 | 0.1155±0.0012 | 0.6167±0.0047 | 0.2924±0.0074 |
| 2.5 | 0.5748 | 0.04331 | 0.1246±0.0011 | 0.5967±0.0125 | 0.2697±0.0060 |
| 3.0 | 0.5615 | 0.04325 | 0.1307±0.0004 | 0.6533±0.0464 | 0.3144±0.0021 |
| 5.0 | 0.5533 | 0.04284 | 0.1406±0.0049 | 0.5033±0.0340 | 0.4434±0.0181 |
| occupancy (binary limit) | — | — | — | — | 0.1525 |

_If gen JSD/MMD fall as tau shrinks toward the occupancy line, field sharpness — not "occupancy" — drives generability._
