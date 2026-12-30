# B1 Q2: frozen PHOENIX-2014 WER of the 500k checkpoints (scripts/b1_stats.py)

Pre-registered rule: prereg/b1_readout_and_controls.md section 2. One pretraining seed, descriptive.

| checkpoint | head seed | dev WER | test WER | best epoch | run |
|---|---|---|---|---|---|
| pixel at P-D settings (P6a) | 0 | 41.6 | 41.2 | 22 | results/journal/20261125_b1_p6a_500k_frozen_phoenix_s0 |
| pixel at P-D settings (P6a) | 1 | 41.6 | 41.0 | 39 | results/journal/20261125_b1_p6a_500k_frozen_phoenix_s1 |
| pixel at P-D settings (P6a) | 2 | 42.2 | 41.6 | 28 | results/journal/20261125_b1_p6a_500k_frozen_phoenix_s2 |
| pixel at P-D settings (P6a) | mean | 41.80 | 41.27 | | |
| P-B 500k | 0 | 43.4 | 43.9 | 36 | results/journal/20261125_b1_pB_500k_frozen_phoenix_s0 |
| P-B 500k | 1 | 43.2 | 43.1 | 37 | results/journal/20261125_b1_pB_500k_frozen_phoenix_s1 |
| P-B 500k | 2 | 43.9 | 43.1 | 36 | results/journal/20261125_b1_pB_500k_frozen_phoenix_s2 |
| P-B 500k | mean | 43.50 | 43.37 | | |
| P-D 500k (diag1) | 0 | 39.4 | 38.8 | 39 | results/journal/20261125_b1_pDdiag1_500k_frozen_phoenix_s0 |
| P-D 500k (diag1) | 1 | 39.2 | 39.5 | 36 | results/journal/20261125_b1_pDdiag1_500k_frozen_phoenix_s1 |
| P-D 500k (diag1) | 2 | 39.4 | 39.1 | 22 | results/journal/20261125_b1_pDdiag1_500k_frozen_phoenix_s2 |
| P-D 500k (diag1) | mean | 39.33 | 39.13 | | |
| P-D pose terms only (P6b) | 0 | 39.7 | 39.6 | 21 | results/journal/20261125_b1_p6b_500k_frozen_phoenix_s0 |
| P-D pose terms only (P6b) | 1 | 39.9 | 39.1 | 35 | results/journal/20261125_b1_p6b_500k_frozen_phoenix_s1 |
| P-D pose terms only (P6b) | 2 | 39.6 | 38.7 | 21 | results/journal/20261125_b1_p6b_500k_frozen_phoenix_s2 |
| P-D pose terms only (P6b) | mean | 39.73 | 39.13 | | |

Gap m(P-B 500k) - m(P-D 500k) = 4.17 dev WER (threshold 1.5).
Share s of pixel at P-D settings = 0.408.
Descriptive: share of P-D pose terms only = 0.904.
Descriptive (not in the rule): m(pixel at P-D settings) - m(P-D 500k) = 2.47 dev WER; every P-D head seed below every pixel-at-P-D-settings head seed: True.

**Pre-registered outcome: partial.**
Best dev epoch = last epoch (flag): pixel at P-D settings (P6a) s1, P-D 500k (diag1) s0.
