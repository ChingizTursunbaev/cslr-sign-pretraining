# B2 statistics, block 4 (runs of 20261130)

Written 2026-12-19T04:18:33+09:00 by scripts/b2_stats.py (sha256 7e6049086a5a9c31584a61f12675fcd319b8eff60f3e5aaac814b708e336c1ca), commit 136d9193e508c785784bdc24daf07851770bf99f.
Registered rules: prereg/b2_matched_settings_OSF.md + Addenda 1-3 (crop arm: Addendum 2). Dev decides; test reported.
Permutation p: robustness to head-seed noise only, no significance level.

## Result

```
{
 "readout": "stage3",
 "seed_means_dev": {
  "Sign-Pix-M": {
   "0": "44.6667 (= 134/3)",
   "1": "44.3000 (= 443/10)",
   "2": "44.9000 (= 449/10)",
   "arm mean": "44.6222 (= 2008/45)"
  },
  "Sign-Pose": {
   "0": "39.6333 (= 1189/30)",
   "1": "39.6000 (= 198/5)",
   "2": "40.7333 (= 611/15)",
   "arm mean": "39.9889 (= 3599/90)"
  }
 },
 "objective at stage3 (PHOENIX-2014 dev)": {
  "category": "HOLDS",
  "delta": "4.6333 (= 139/30)",
  "separated": true,
  "meets_margin": true,
  "worse_than_latent": {
   "Sign-Pix-M": "2.4444 (= 22/9)",
   "Sign-Pose": "1.7778 (= 16/9)"
  }
 },
 "run-level permutation Sign-Pix-M vs Sign-Pose (9 vs 9), dev": {
  "diff": 4.6333,
  "p": 0.0,
  "relabelings": 48620
 }
}
```

## Input runs

| run | dev | test | best epoch | flags |
|---|---|---|---|---|
| results/journal/20261130_b2_pBm_ps0_3M_stage3_frozen_phoenix_s0 | 44.8 | 44.5 | 37 |  |
| results/journal/20261130_b2_pBm_ps0_3M_stage3_frozen_phoenix_s1 | 44.5 | 44.8 | 38 |  |
| results/journal/20261130_b2_pBm_ps0_3M_stage3_frozen_phoenix_s2 | 44.7 | 44.4 | 37 |  |
| results/journal/20261130_b2_pBm_ps1_3M_stage3_frozen_phoenix_s0 | 44.5 | 45.1 | 35 |  |
| results/journal/20261130_b2_pBm_ps1_3M_stage3_frozen_phoenix_s1 | 44.3 | 44.2 | 39 | best dev epoch = last epoch (flagged, not extended) |
| results/journal/20261130_b2_pBm_ps1_3M_stage3_frozen_phoenix_s2 | 44.1 | 44.5 | 36 |  |
| results/journal/20261130_b2_pBm_ps2_3M_stage3_frozen_phoenix_s0 | 44.9 | 44.0 | 38 |  |
| results/journal/20261130_b2_pBm_ps2_3M_stage3_frozen_phoenix_s1 | 45.3 | 44.5 | 38 |  |
| results/journal/20261130_b2_pBm_ps2_3M_stage3_frozen_phoenix_s2 | 44.5 | 44.5 | 38 |  |
| results/journal/20261130_b2_pD_ps0_3M_stage3_frozen_phoenix_r2_s0 | 39.6 | 40.1 | 35 |  |
| results/journal/20261130_b2_pD_ps0_3M_stage3_frozen_phoenix_r2_s1 | 39.4 | 39.9 | 36 |  |
| results/journal/20261130_b2_pD_ps0_3M_stage3_frozen_phoenix_r2_s2 | 39.9 | 41.0 | 23 |  |
| results/journal/20261130_b2_pD_ps1_3M_stage3_frozen_phoenix_s0 | 39.9 | 39.8 | 38 |  |
| results/journal/20261130_b2_pD_ps1_3M_stage3_frozen_phoenix_s1 | 39.6 | 39.6 | 39 | best dev epoch = last epoch (flagged, not extended) |
| results/journal/20261130_b2_pD_ps1_3M_stage3_frozen_phoenix_s2 | 39.3 | 40.2 | 38 |  |
| results/journal/20261130_b2_pD_ps2_3M_stage3_frozen_phoenix_s0 | 40.5 | 40.7 | 37 |  |
| results/journal/20261130_b2_pD_ps2_3M_stage3_frozen_phoenix_s1 | 40.7 | 40.5 | 37 |  |
| results/journal/20261130_b2_pD_ps2_3M_stage3_frozen_phoenix_s2 | 41.0 | 40.5 | 36 |  |
