# B2 statistics, block 1a (runs of 20261130)

Written 2026-12-10T21:00:41+09:00 by scripts/b2_stats.py (sha256 7e6049086a5a9c31584a61f12675fcd319b8eff60f3e5aaac814b708e336c1ca), commit 6165540fe7b7962a3286745c15a5ffac10fefce8.
Registered rules: prereg/b2_matched_settings_OSF.md + Addenda 1-3 (crop arm: Addendum 2). Dev decides; test reported.
Permutation p: robustness to head-seed noise only, no significance level.

## Result

```
{
 "datasets": {
  "CSL-Daily": {
   "seed_means_dev": {
    "Sign-Pix-M": {
     "0": "48.7000 (= 487/10)",
     "1": "49.0333 (= 1471/30)",
     "2": "49.0000 (= 49/1)",
     "arm mean": "48.9111 (= 2201/45)"
    },
    "Sign-Pose": {
     "0": "41.5667 (= 1247/30)",
     "1": "40.8333 (= 245/6)",
     "2": "41.6333 (= 1249/30)",
     "arm mean": "41.3444 (= 3721/90)"
    },
    "Sign-Pix": {
     "0": "51.9333 (= 779/15)",
     "1": "54.6000 (= 273/5)",
     "arm mean": "53.2667 (= 799/15)"
    }
   },
   "seed_means_test": {
    "Sign-Pix-M": {
     "0": "48.4000 (= 242/5)",
     "1": "48.5333 (= 728/15)",
     "2": "48.6000 (= 243/5)",
     "arm mean": "48.5111 (= 2183/45)"
    },
    "Sign-Pose": {
     "0": "40.9667 (= 1229/30)",
     "1": "40.6000 (= 203/5)",
     "2": "40.6000 (= 203/5)",
     "arm mean": "40.7222 (= 733/18)"
    },
    "Sign-Pix": {
     "0": "52.1333 (= 782/15)",
     "1": "53.6000 (= 268/5)",
     "arm mean": "52.8667 (= 793/15)"
    }
   },
   "s3M (descriptive)": "0.3653 (= 392/1073)",
   "run-level permutation Sign-Pix-M vs Sign-Pose (9 vs 9), dev": {
    "diff": 7.5667,
    "p": 0.0,
    "relabelings": 48620
   },
   "run-level permutation Sign-Pix-M vs Sign-Pose (9 vs 9), test": {
    "diff": 7.7889,
    "p": 0.0,
    "relabelings": 48620
   }
  },
  "PHOENIX-2014": {
   "seed_means_dev": {
    "Sign-Pix-M": {
     "0": "42.1667 (= 253/6)",
     "1": "42.6667 (= 128/3)",
     "2": "41.7000 (= 417/10)",
     "arm mean": "42.1778 (= 1898/45)"
    },
    "Sign-Pose": {
     "0": "38.2333 (= 1147/30)",
     "1": "37.7333 (= 566/15)",
     "2": "38.6667 (= 116/3)",
     "arm mean": "38.2111 (= 3439/90)"
    },
    "Sign-Pix": {
     "0": "43.9667 (= 1319/30)",
     "1": "45.2333 (= 1357/30)",
     "arm mean": "44.6000 (= 223/5)"
    }
   },
   "seed_means_test": {
    "Sign-Pix-M": {
     "0": "41.5333 (= 623/15)",
     "1": "42.2333 (= 1267/30)",
     "2": "41.9000 (= 419/10)",
     "arm mean": "41.8889 (= 377/9)"
    },
    "Sign-Pose": {
     "0": "38.0000 (= 38/1)",
     "1": "37.4667 (= 562/15)",
     "2": "38.4000 (= 192/5)",
     "arm mean": "37.9556 (= 1708/45)"
    },
    "Sign-Pix": {
     "0": "43.0667 (= 646/15)",
     "1": "44.4333 (= 1333/30)",
     "arm mean": "43.7500 (= 175/4)"
    }
   },
   "s3M (descriptive)": "0.3791 (= 218/575)",
   "run-level permutation Sign-Pix-M vs Sign-Pose (9 vs 9), dev": {
    "diff": 3.9667,
    "p": 0.0,
    "relabelings": 48620
   },
   "run-level permutation Sign-Pix-M vs Sign-Pose (9 vs 9), test": {
    "diff": 3.9333,
    "p": 0.0,
    "relabelings": 48620
   }
  }
 },
 "Comparison 1 (dev, decides)": {
  "category": "HOLDS",
  "CSL-Daily": {
   "delta": "7.5667 (= 227/30)",
   "separated": true,
   "meets_margin": true,
   "margin": "3.0200 (= 151/50)"
  },
  "PHOENIX-2014": {
   "delta": "3.9667 (= 119/30)",
   "separated": true,
   "meets_margin": true,
   "margin": "1.6600 (= 83/50)"
  }
 },
 "Comparison 1 quantities on test (reported, no category)": {
  "CSL-Daily": {
   "delta": "7.7889 (= 701/90)",
   "separated": true,
   "meets_margin": true,
   "margin": "3.0200 (= 151/50)"
  },
  "PHOENIX-2014": {
   "delta": "3.9333 (= 59/15)",
   "separated": true,
   "meets_margin": true,
   "margin": "1.6600 (= 83/50)"
  }
 }
}
```

## Input runs

| run | dev | test | best epoch | flags |
|---|---|---|---|---|
| results/journal/20261130_b2_pBm_ps0_3M_frozen_csl_s0 | 48.8 | 48.2 | 37 |  |
| results/journal/20261130_b2_pBm_ps0_3M_frozen_csl_s1 | 48.2 | 48.4 | 38 |  |
| results/journal/20261130_b2_pBm_ps0_3M_frozen_csl_s2 | 49.1 | 48.6 | 36 |  |
| results/journal/20261130_b2_pBm_ps1_3M_frozen_csl_s0 | 50.6 | 49.9 | 38 |  |
| results/journal/20261130_b2_pBm_ps1_3M_frozen_csl_s1 | 48.3 | 47.8 | 37 |  |
| results/journal/20261130_b2_pBm_ps1_3M_frozen_csl_s2 | 48.2 | 47.9 | 36 |  |
| results/journal/20261130_b2_pBm_ps2_3M_frozen_csl_s0 | 48.8 | 48.6 | 36 |  |
| results/journal/20261130_b2_pBm_ps2_3M_frozen_csl_s1 | 49.1 | 48.8 | 38 |  |
| results/journal/20261130_b2_pBm_ps2_3M_frozen_csl_s2 | 49.1 | 48.4 | 36 |  |
| results/journal/20261025_partC_pD_3M_frozen_csl_s0 | 41.9 | 41.2 | 38 |  |
| results/journal/20261025_partC_pD_3M_frozen_csl_s1 | 41.4 | 40.9 | 23 |  |
| results/journal/20261025_partC_pD_3M_frozen_csl_s2 | 41.4 | 40.8 | 36 |  |
| results/journal/20261027_partC_pD_ps1_3M_frozen_csl_s0 | 41.1 | 41.1 | 36 |  |
| results/journal/20261027_partC_pD_ps1_3M_frozen_csl_s1 | 41.0 | 40.6 | 35 |  |
| results/journal/20261027_partC_pD_ps1_3M_frozen_csl_s2 | 40.4 | 40.1 | 36 |  |
| results/journal/20261130_b2_pD_ps2_3M_frozen_csl_s0 | 41.8 | 40.6 | 39 | best dev epoch = last epoch (flagged, not extended) |
| results/journal/20261130_b2_pD_ps2_3M_frozen_csl_s1 | 41.5 | 40.6 | 39 | best dev epoch = last epoch (flagged, not extended) |
| results/journal/20261130_b2_pD_ps2_3M_frozen_csl_s2 | 41.6 | 40.6 | 37 |  |
| results/journal/20261024_partC_pB_3M_frozen_csl_s0 | 51.6 | 52.1 | 38 |  |
| results/journal/20261024_partC_pB_3M_frozen_csl_s1 | 51.9 | 51.9 | 35 |  |
| results/journal/20261024_partC_pB_3M_frozen_csl_s2 | 52.3 | 52.4 | 35 |  |
| results/journal/20261027_partC_pB_ps1_3M_frozen_csl_s0 | 54.6 | 53.4 | 38 |  |
| results/journal/20261027_partC_pB_ps1_3M_frozen_csl_s1 | 53.8 | 53.0 | 35 |  |
| results/journal/20261027_partC_pB_ps1_3M_frozen_csl_s2 | 55.4 | 54.4 | 39 | best dev epoch = last epoch (flagged, not extended) |
| results/journal/20261130_b2_pBm_ps0_3M_frozen_phoenix_s0 | 41.8 | 41.5 | 39 | best dev epoch = last epoch (flagged, not extended) |
| results/journal/20261130_b2_pBm_ps0_3M_frozen_phoenix_s1 | 42.2 | 41.4 | 35 |  |
| results/journal/20261130_b2_pBm_ps0_3M_frozen_phoenix_s2 | 42.5 | 41.7 | 36 |  |
| results/journal/20261130_b2_pBm_ps1_3M_frozen_phoenix_s0 | 42.7 | 42.5 | 27 |  |
| results/journal/20261130_b2_pBm_ps1_3M_frozen_phoenix_s1 | 42.6 | 42.0 | 38 |  |
| results/journal/20261130_b2_pBm_ps1_3M_frozen_phoenix_s2 | 42.7 | 42.2 | 21 |  |
| results/journal/20261130_b2_pBm_ps2_3M_frozen_phoenix_s0 | 41.8 | 41.9 | 37 |  |
| results/journal/20261130_b2_pBm_ps2_3M_frozen_phoenix_s1 | 41.5 | 42.0 | 38 |  |
| results/journal/20261130_b2_pBm_ps2_3M_frozen_phoenix_s2 | 41.8 | 41.8 | 37 |  |
| results/journal/20261028_partC_pD_3M_frozen_phoenix_s0 | 37.7 | 38.2 | 36 |  |
| results/journal/20261028_partC_pD_3M_frozen_phoenix_s1 | 38.3 | 37.3 | 36 |  |
| results/journal/20261028_partC_pD_3M_frozen_phoenix_s2 | 38.7 | 38.5 | 22 |  |
| results/journal/20261029_partC_pD_ps1_3M_frozen_phoenix_s0 | 37.9 | 37.5 | 21 |  |
| results/journal/20261029_partC_pD_ps1_3M_frozen_phoenix_s1 | 37.3 | 37.0 | 20 |  |
| results/journal/20261029_partC_pD_ps1_3M_frozen_phoenix_s2 | 38.0 | 37.9 | 21 |  |
| results/journal/20261130_b2_pD_ps2_3M_frozen_phoenix_s0 | 38.9 | 38.7 | 20 |  |
| results/journal/20261130_b2_pD_ps2_3M_frozen_phoenix_s1 | 38.7 | 37.8 | 24 |  |
| results/journal/20261130_b2_pD_ps2_3M_frozen_phoenix_s2 | 38.4 | 38.7 | 22 |  |
| results/journal/20261028_partC_pB_3M_frozen_phoenix_s0 | 43.8 | 42.4 | 37 |  |
| results/journal/20261028_partC_pB_3M_frozen_phoenix_s1 | 43.8 | 43.5 | 39 | best dev epoch = last epoch (flagged, not extended) |
| results/journal/20261028_partC_pB_3M_frozen_phoenix_s2 | 44.3 | 43.3 | 39 | best dev epoch = last epoch (flagged, not extended) |
| results/journal/20261029_partC_pB_ps1_3M_frozen_phoenix_s0 | 44.5 | 44.2 | 38 |  |
| results/journal/20261029_partC_pB_ps1_3M_frozen_phoenix_s1 | 46.0 | 45.1 | 23 |  |
| results/journal/20261029_partC_pB_ps1_3M_frozen_phoenix_s2 | 45.2 | 44.0 | 37 |  |
