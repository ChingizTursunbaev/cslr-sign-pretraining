# Arm names

| Code in this repository | Name in the article | Pretraining video | Target and settings |
|---|---|---|---|
| `P-A` (`pA`) | Kin-Pix | 53.7 h Kinetics-400 | pixels, mask 0.9, 32 x 1 |
| `P-B` (`pB`) | Sign-Pix | 53.7 h How2Sign | pixels, mask 0.9, 32 x 1 |
| `P-D` (`pD`) | Sign-Pose | 53.7 h How2Sign | pose, mask 0.8, 16 x 2 |
| `P-A-M` (`pAm`) | Kin-Pix-M | 53.7 h Kinetics-400 | pixels at the settings of the pose arm (mask 0.8, 16 x 2) |
| `P-B-M` (`pBm`) | Sign-Pix-M | 53.7 h How2Sign | pixels at the settings of the pose arm |
| `P-B-C` (`pBc`) | Sign-Pix-C | 53.7 h How2Sign, cropped to the signer | as Sign-Pix-M |
| `P-A'` (`pAprime`) | Kin-Pix′ | 13.48 h hand-visible Kinetics-400 | as Kin-Pix |
| `P-C` (`pC`) | Kin-Pose′ | 13.48 h hand-visible Kinetics-400 | as Sign-Pose |
| `P-B'` (`pBprime`) | Sign-Pix′ | 13.48 h How2Sign subset | as Sign-Pix |
| `P-D'` (`pDprime`) | Sign-Pose′ | 13.48 h How2Sign subset | as Sign-Pose |

Settings `a x b`: videos per batch x windows per video. `ps0`-`ps2` are pretraining seeds, `s0`-`s4` head seeds.
The OSF registration uses the names of the article.
