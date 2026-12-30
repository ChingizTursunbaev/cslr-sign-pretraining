# B2 statistics, block 2 (runs of 20261130)

Written 2026-12-14T23:36:53+09:00 by scripts/b2_stats.py (sha256 7e6049086a5a9c31584a61f12675fcd319b8eff60f3e5aaac814b708e336c1ca), commit 61f305caadb845a5994a4a13320bbf034db1c64c.
Registered rules: prereg/b2_matched_settings_OSF.md + Addenda 1-3 (crop arm: Addendum 2). Dev decides; test reported.
Permutation p: robustness to head-seed noise only, no significance level.

## Result

```
{
 "readout": "grid2x2",
 "seed_means_dev": {
  "Sign-Pix-M": {
   "0": "39.5333 (= 593/15)",
   "1": "39.3667 (= 1181/30)",
   "2": "38.8667 (= 583/15)",
   "arm mean": "39.2556 (= 3533/90)"
  },
  "Sign-Pose": {
   "0": "37.5000 (= 75/2)",
   "1": "37.0000 (= 37/1)",
   "2": "38.2000 (= 191/5)",
   "arm mean": "37.5667 (= 1127/30)"
  },
  "Kin-Pix-M": {
   "0": "38.5333 (= 578/15)",
   "1": "38.9667 (= 1169/30)",
   "2": "38.7667 (= 1163/30)",
   "arm mean": "38.7556 (= 1744/45)"
  }
 },
 "objective at grid2x2 (PHOENIX-2014 dev)": {
  "category": "HOLDS",
  "delta": "1.6889 (= 76/45)",
  "separated": true,
  "meets_margin": true,
  "worse_than_latent": {
   "Sign-Pix-M": "-2.9222 (= -263/90)",
   "Sign-Pose": "-0.6444 (= -29/45)"
  }
 },
 "run-level permutation Sign-Pix-M vs Sign-Pose (9 vs 9), dev": {
  "diff": 1.6889,
  "p": 0.0001,
  "relabelings": 48620
 },
 "corpus at grid (PHOENIX-2014 dev)": {
  "category": "NO CORPUS GAIN DETECTED",
  "B source": "0.25 x Delta_obj (matched settings)",
  "delta": "-0.5000 (= -1/2)",
  "B": "0.9917 (= 119/120)",
  "twoB": "1.9833 (= 119/60)",
  "within_B": true,
  "max_pix_seed_below_kin_mean": "-0.1111 (= -1/9)",
  "no_seed_beyond_2B": true,
  "separated_pix_better": false,
  "worse_than_latent": {
   "Kin-Pix-M": "-3.3556 (= -151/45)",
   "Sign-Pix-M": "-2.9222 (= -263/90)"
  }
 },
 "run-level permutation Kin-Pix-M vs Sign-Pix-M at grid (9 vs 9), dev": {
  "diff": -0.5,
  "p": 0.0166,
  "relabelings": 48620
 }
}
```

## Input runs

| run | dev | test | best epoch | flags |
|---|---|---|---|---|
| results/journal/20261130_b2_pBm_ps0_3M_grid2x2_frozen_phoenix_s0 | 39.6 | 39.3 | 35 |  |
| results/journal/20261130_b2_pBm_ps0_3M_grid2x2_frozen_phoenix_s1 | 39.6 | 39.4 | 20 |  |
| results/journal/20261130_b2_pBm_ps0_3M_grid2x2_frozen_phoenix_s2 | 39.4 | 38.5 | 37 |  |
| results/journal/20261130_b2_pBm_ps1_3M_grid2x2_frozen_phoenix_s0 | 39.1 | 39.7 | 35 |  |
| results/journal/20261130_b2_pBm_ps1_3M_grid2x2_frozen_phoenix_s1 | 39.7 | 39.4 | 37 |  |
| results/journal/20261130_b2_pBm_ps1_3M_grid2x2_frozen_phoenix_s2 | 39.3 | 39.2 | 35 |  |
| results/journal/20261130_b2_pBm_ps2_3M_grid2x2_frozen_phoenix_s0 | 39.2 | 39.3 | 37 |  |
| results/journal/20261130_b2_pBm_ps2_3M_grid2x2_frozen_phoenix_s1 | 39.0 | 38.5 | 39 | best dev epoch = last epoch (flagged, not extended) |
| results/journal/20261130_b2_pBm_ps2_3M_grid2x2_frozen_phoenix_s2 | 38.4 | 37.7 | 35 |  |
| results/journal/20261130_b2_pD_ps0_3M_grid2x2_frozen_phoenix_s0 | 37.8 | 37.0 | 35 |  |
| results/journal/20261130_b2_pD_ps0_3M_grid2x2_frozen_phoenix_s1 | 37.5 | 37.6 | 29 |  |
| results/journal/20261130_b2_pD_ps0_3M_grid2x2_frozen_phoenix_s2 | 37.2 | 37.2 | 37 |  |
| results/journal/20261130_b2_pD_ps1_3M_grid2x2_frozen_phoenix_s0 | 37.0 | 37.8 | 35 |  |
| results/journal/20261130_b2_pD_ps1_3M_grid2x2_frozen_phoenix_s1 | 36.8 | 37.3 | 36 |  |
| results/journal/20261130_b2_pD_ps1_3M_grid2x2_frozen_phoenix_s2 | 37.2 | 37.4 | 23 |  |
| results/journal/20261130_b2_pD_ps2_3M_grid2x2_frozen_phoenix_s0 | 38.5 | 38.0 | 22 |  |
| results/journal/20261130_b2_pD_ps2_3M_grid2x2_frozen_phoenix_s1 | 37.8 | 38.3 | 38 |  |
| results/journal/20261130_b2_pD_ps2_3M_grid2x2_frozen_phoenix_s2 | 38.3 | 37.5 | 35 |  |
| results/journal/20261130_b2_pAm_ps0_3M_grid2x2_frozen_phoenix_s0 | 38.8 | 38.4 | 20 |  |
| results/journal/20261130_b2_pAm_ps0_3M_grid2x2_frozen_phoenix_s1 | 38.2 | 38.5 | 36 |  |
| results/journal/20261130_b2_pAm_ps0_3M_grid2x2_frozen_phoenix_s2 | 38.6 | 38.7 | 39 | best dev epoch = last epoch (flagged, not extended) |
| results/journal/20261130_b2_pAm_ps1_3M_grid2x2_frozen_phoenix_s0 | 38.8 | 38.7 | 39 | best dev epoch = last epoch (flagged, not extended) |
| results/journal/20261130_b2_pAm_ps1_3M_grid2x2_frozen_phoenix_s1 | 39.5 | 38.9 | 36 |  |
| results/journal/20261130_b2_pAm_ps1_3M_grid2x2_frozen_phoenix_s2 | 38.6 | 38.6 | 36 |  |
| results/journal/20261130_b2_pAm_ps2_3M_grid2x2_frozen_phoenix_s0 | 38.8 | 38.4 | 39 | best dev epoch = last epoch (flagged, not extended) |
| results/journal/20261130_b2_pAm_ps2_3M_grid2x2_frozen_phoenix_s1 | 38.6 | 40.1 | 34 |  |
| results/journal/20261130_b2_pAm_ps2_3M_grid2x2_frozen_phoenix_s2 | 38.9 | 39.2 | 28 |  |
