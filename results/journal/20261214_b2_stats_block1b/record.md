# B2 statistics, block 1b (runs of 20261130)

Written 2026-12-14T23:36:35+09:00 by scripts/b2_stats.py (sha256 7e6049086a5a9c31584a61f12675fcd319b8eff60f3e5aaac814b708e336c1ca), commit 61f305caadb845a5994a4a13320bbf034db1c64c.
Registered rules: prereg/b2_matched_settings_OSF.md + Addenda 1-3 (crop arm: Addendum 2). Dev decides; test reported.
Permutation p: robustness to head-seed noise only, no significance level.

## Result

```
{
 "Comparison 1 (from block 1a)": "HOLDS",
 "datasets": {
  "CSL-Daily": {
   "seed_means_dev": {
    "Kin-Pix-M": {
     "0": "49.7000 (= 497/10)",
     "1": "51.7667 (= 1553/30)",
     "2": "50.6000 (= 253/5)",
     "arm mean": "50.6889 (= 2281/45)"
    },
    "Sign-Pix-M": {
     "0": "48.7000 (= 487/10)",
     "1": "49.0333 (= 1471/30)",
     "2": "49.0000 (= 49/1)",
     "arm mean": "48.9111 (= 2201/45)"
    }
   },
   "seed_means_test": {
    "Kin-Pix-M": {
     "0": "49.0333 (= 1471/30)",
     "1": "50.7667 (= 1523/30)",
     "2": "50.1333 (= 752/15)",
     "arm mean": "49.9778 (= 2249/45)"
    },
    "Sign-Pix-M": {
     "0": "48.4000 (= 242/5)",
     "1": "48.5333 (= 728/15)",
     "2": "48.6000 (= 243/5)",
     "arm mean": "48.5111 (= 2183/45)"
    }
   },
   "B": "1.8917 (= 227/120)",
   "B source": "0.25 x Delta_obj (matched settings)",
   "run-level permutation Kin-Pix-M vs Sign-Pix-M (9 vs 9), dev": {
    "diff": 1.7778,
    "p": 0.0008,
    "relabelings": 48620
   },
   "run-level permutation Kin-Pix-M vs Sign-Pix-M (9 vs 9), test": {
    "diff": 1.4667,
    "p": 0.0014,
    "relabelings": 48620
   }
  },
  "PHOENIX-2014": {
   "seed_means_dev": {
    "Kin-Pix-M": {
     "0": "41.8000 (= 209/5)",
     "1": "42.2667 (= 634/15)",
     "2": "42.2667 (= 634/15)",
     "arm mean": "42.1111 (= 379/9)"
    },
    "Sign-Pix-M": {
     "0": "42.1667 (= 253/6)",
     "1": "42.6667 (= 128/3)",
     "2": "41.7000 (= 417/10)",
     "arm mean": "42.1778 (= 1898/45)"
    }
   },
   "seed_means_test": {
    "Kin-Pix-M": {
     "0": "42.2667 (= 634/15)",
     "1": "42.2333 (= 1267/30)",
     "2": "41.9333 (= 629/15)",
     "arm mean": "42.1444 (= 3793/90)"
    },
    "Sign-Pix-M": {
     "0": "41.5333 (= 623/15)",
     "1": "42.2333 (= 1267/30)",
     "2": "41.9000 (= 419/10)",
     "arm mean": "41.8889 (= 377/9)"
    }
   },
   "B": "0.9917 (= 119/120)",
   "B source": "0.25 x Delta_obj (matched settings)",
   "run-level permutation Kin-Pix-M vs Sign-Pix-M (9 vs 9), dev": {
    "diff": -0.0667,
    "p": 0.7562,
    "relabelings": 48620
   },
   "run-level permutation Kin-Pix-M vs Sign-Pix-M (9 vs 9), test": {
    "diff": 0.2556,
    "p": 0.1627,
    "relabelings": 48620
   }
  }
 },
 "Comparison 2 (dev, decides)": {
  "category": "NO CORPUS GAIN DETECTED",
  "CSL-Daily": {
   "delta": "1.7778 (= 16/9)",
   "B": "1.8917 (= 227/120)",
   "twoB": "3.7833 (= 227/60)",
   "within_B": true,
   "max_pix_seed_below_kin_mean": "1.9889 (= 179/90)",
   "no_seed_beyond_2B": true,
   "separated_pix_better": true
  },
  "PHOENIX-2014": {
   "delta": "-0.0667 (= -1/15)",
   "B": "0.9917 (= 119/120)",
   "twoB": "1.9833 (= 119/60)",
   "within_B": true,
   "max_pix_seed_below_kin_mean": "0.4111 (= 37/90)",
   "no_seed_beyond_2B": true,
   "separated_pix_better": false
  }
 },
 "Comparison 2 quantities on test (reported, no category)": {
  "CSL-Daily": {
   "delta": "1.4667 (= 22/15)",
   "B": "1.8917 (= 227/120)",
   "twoB": "3.7833 (= 227/60)",
   "within_B": true,
   "max_pix_seed_below_kin_mean": "1.5778 (= 71/45)",
   "no_seed_beyond_2B": true,
   "separated_pix_better": true
  },
  "PHOENIX-2014": {
   "delta": "0.2556 (= 23/90)",
   "B": "0.9917 (= 119/120)",
   "twoB": "1.9833 (= 119/60)",
   "within_B": true,
   "max_pix_seed_below_kin_mean": "0.6111 (= 11/18)",
   "no_seed_beyond_2B": true,
   "separated_pix_better": false
  }
 }
}
```

## Input runs

| run | dev | test | best epoch | flags |
|---|---|---|---|---|
| results/journal/20261130_b2_pAm_ps0_3M_frozen_csl_s0 | 49.8 | 49.4 | 38 |  |
| results/journal/20261130_b2_pAm_ps0_3M_frozen_csl_s1 | 49.7 | 49.1 | 38 |  |
| results/journal/20261130_b2_pAm_ps0_3M_frozen_csl_s2 | 49.6 | 48.6 | 35 |  |
| results/journal/20261130_b2_pAm_ps1_3M_frozen_csl_s0 | 51.3 | 50.4 | 39 | best dev epoch = last epoch (flagged, not extended) |
| results/journal/20261130_b2_pAm_ps1_3M_frozen_csl_s1 | 52.4 | 51.7 | 38 |  |
| results/journal/20261130_b2_pAm_ps1_3M_frozen_csl_s2 | 51.6 | 50.2 | 36 |  |
| results/journal/20261130_b2_pAm_ps2_3M_frozen_csl_s0 | 50.5 | 49.8 | 38 |  |
| results/journal/20261130_b2_pAm_ps2_3M_frozen_csl_s1 | 50.5 | 50.0 | 35 |  |
| results/journal/20261130_b2_pAm_ps2_3M_frozen_csl_s2 | 50.8 | 50.6 | 35 |  |
| results/journal/20261130_b2_pAm_ps0_3M_frozen_phoenix_s0 | 41.9 | 42.5 | 31 |  |
| results/journal/20261130_b2_pAm_ps0_3M_frozen_phoenix_s1 | 41.7 | 42.2 | 39 | best dev epoch = last epoch (flagged, not extended) |
| results/journal/20261130_b2_pAm_ps0_3M_frozen_phoenix_s2 | 41.8 | 42.1 | 24 |  |
| results/journal/20261130_b2_pAm_ps1_3M_frozen_phoenix_s0 | 42.4 | 42.1 | 22 |  |
| results/journal/20261130_b2_pAm_ps1_3M_frozen_phoenix_s1 | 42.1 | 42.9 | 35 |  |
| results/journal/20261130_b2_pAm_ps1_3M_frozen_phoenix_s2 | 42.3 | 41.7 | 37 |  |
| results/journal/20261130_b2_pAm_ps2_3M_frozen_phoenix_s0 | 42.5 | 42.0 | 37 |  |
| results/journal/20261130_b2_pAm_ps2_3M_frozen_phoenix_s1 | 42.2 | 41.9 | 39 | best dev epoch = last epoch (flagged, not extended) |
| results/journal/20261130_b2_pAm_ps2_3M_frozen_phoenix_s2 | 42.1 | 41.9 | 36 |  |
