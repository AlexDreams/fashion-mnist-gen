| Niveau | KID Inception ×10³ ↓ | Fashion-KID ↓ | Précision classe ↑ | Couverture classes ↑ | Couverture caract. ↑ | Diversité / réel | Classes effondrées | Test humain (pris pour vrai) | Entraînement | Temps / image | Paramètres |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Référence · vraies images | -0.21 ± 0.00 | -0.32 ± 0.00 | 89.2% | 100% | 50.6% | 1.01 | 0 | 88% (n=60) | — | — | — |
| 0 · VAE | 44.83 ± 0.71 | 107.16 ± 2.87 | 73.1% | 80% | 31.4% | 0.78 | 0 | 57% (n=60) | 259 s (30 ép.) | 2.46e-05 s | 551 728 |
| 1 · GAN | 27.81 ± 0.49 | 5.58 ± 0.40 | 91.6% | 100% | 38.5% | 1.00 | 0 | 22% (n=60) | 356 s (30 ép.) | 4.32e-05 s | 653 025 |
| 2 · Diffusion DDPM 1000 pas, guidance 2 | 10.65 ± 0.59 | 41.86 ± 10.08 | 93.5% | 100% | 32.0% | 0.87 | 0 | — | 1063 s (30 ép.) | 1.07e+00 s | 351 329 |
| 2 · Diffusion DDIM 50 pas, guidance 2 | 12.78 ± 0.43 | 30.90 ± 1.95 | 92.8% | 100% | 31.7% | 0.91 | 0 | 65% (n=60) | 1063 s (30 ép.) | 2.14e-02 s | 351 329 |
| 2 · Diffusion DDIM 10 pas, guidance 2 | 19.52 ± 0.65 | 33.70 ± 2.48 | 92.6% | 97% | 31.1% | 0.82 | 0 | — | 1063 s (30 ép.) | 4.19e-03 s | 351 329 |
| 3 · Diffusion latente DDPM 1000 pas, guidance 3 | 25.77 ± 0.41 | 45.31 ± 7.21 | 89.4% | 90% | 36.3% | 0.86 | 0 | — | 132 s (100 ép.) + VAE 259 s | 2.91e-02 s | 1 110 176 |
| 3 · Diffusion latente DDIM 50 pas, guidance 3 | 26.14 ± 0.11 | 49.18 ± 1.47 | 88.5% | 90% | 35.6% | 0.84 | 0 | 75% (n=60) | 132 s (100 ép.) + VAE 259 s | 1.87e-03 s | 1 110 176 |
| 3 · Diffusion latente DDIM 10 pas, guidance 3 | 26.26 ± 0.19 | 52.11 ± 1.26 | 89.4% | 90% | 34.4% | 0.77 | 0 | — | 132 s (100 ép.) + VAE 259 s | 3.54e-04 s | 1 110 176 |

Partition : final · 100 images par classe · graines 2029, 2030, 2031 · appareil NVIDIA GeForce RTX 3060 Laptop GPU. Précision du classifieur sur les vraies images évaluées : 91.4%.
