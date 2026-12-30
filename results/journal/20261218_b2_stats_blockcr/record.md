# B2 statistics, block cr (runs of 20261130)

Written 2026-12-18T03:02:42+09:00 by scripts/b2_stats.py (sha256 7e6049086a5a9c31584a61f12675fcd319b8eff60f3e5aaac814b708e336c1ca), commit df88def35f2687205e1f393edb3dc303fe5afc8c.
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
    },
    "Sign-Pix-C": {
     "0": "46.6000 (= 233/5)",
     "1": "46.4000 (= 232/5)",
     "2": "47.4333 (= 1423/30)",
     "arm mean": "46.8111 (= 4213/90)"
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
    },
    "Sign-Pix-C": {
     "0": "45.9000 (= 459/10)",
     "1": "45.8333 (= 275/6)",
     "2": "47.0333 (= 1411/30)",
     "arm mean": "46.2556 (= 4163/90)"
    }
   },
   "B (Comparison 2's)": "1.8917 (= 227/120)",
   "B source": "0.25 x Delta_obj (matched settings)",
   "run-level permutation Kin-Pix-M vs Sign-Pix-C (9 vs 9), dev": {
    "diff": 3.8778,
    "p": 0.0,
    "relabelings": 48620
   },
   "run-level permutation Kin-Pix-M vs Sign-Pix-C (9 vs 9), test": {
    "diff": 3.7222,
    "p": 0.0,
    "relabelings": 48620
   },
   "(b) framing, descriptive (no category)": {
    "dev": {
     "delta_frame": "2.1000 (= 21/10)",
     "Sign-Pix-M seed means range": [
      "48.7000 (= 487/10)",
      "49.0333 (= 1471/30)"
     ],
     "Sign-Pix-C seed means range": [
      "46.4000 (= 232/5)",
      "47.4333 (= 1423/30)"
     ]
    },
    "test": {
     "delta_frame": "2.2556 (= 203/90)",
     "Sign-Pix-M seed means range": [
      "48.4000 (= 242/5)",
      "48.6000 (= 243/5)"
     ],
     "Sign-Pix-C seed means range": [
      "45.8333 (= 275/6)",
      "47.0333 (= 1411/30)"
     ]
    }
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
    },
    "Sign-Pix-C": {
     "0": "40.7000 (= 407/10)",
     "1": "40.7667 (= 1223/30)",
     "2": "42.1333 (= 632/15)",
     "arm mean": "41.2000 (= 206/5)"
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
    },
    "Sign-Pix-C": {
     "0": "40.4000 (= 202/5)",
     "1": "40.7000 (= 407/10)",
     "2": "41.8667 (= 628/15)",
     "arm mean": "40.9889 (= 3689/90)"
    }
   },
   "B (Comparison 2's)": "0.9917 (= 119/120)",
   "B source": "0.25 x Delta_obj (matched settings)",
   "run-level permutation Kin-Pix-M vs Sign-Pix-C (9 vs 9), dev": {
    "diff": 0.9111,
    "p": 0.006,
    "relabelings": 48620
   },
   "run-level permutation Kin-Pix-M vs Sign-Pix-C (9 vs 9), test": {
    "diff": 1.1556,
    "p": 0.0013,
    "relabelings": 48620
   },
   "(b) framing, descriptive (no category)": {
    "dev": {
     "delta_frame": "0.9778 (= 44/45)",
     "Sign-Pix-M seed means range": [
      "41.7000 (= 417/10)",
      "42.6667 (= 128/3)"
     ],
     "Sign-Pix-C seed means range": [
      "40.7000 (= 407/10)",
      "42.1333 (= 632/15)"
     ]
    },
    "test": {
     "delta_frame": "0.9000 (= 9/10)",
     "Sign-Pix-M seed means range": [
      "41.5333 (= 623/15)",
      "42.2333 (= 1267/30)"
     ],
     "Sign-Pix-C seed means range": [
      "40.4000 (= 202/5)",
      "41.8667 (= 628/15)"
     ]
    }
   }
  }
 },
 "(a) corpus with the signer filling the frame (dev, decides)": {
  "category": "CORPUS GAIN",
  "CSL-Daily": {
   "delta": "3.8778 (= 349/90)",
   "B": "1.8917 (= 227/120)",
   "twoB": "3.7833 (= 227/60)",
   "within_B": false,
   "max_crop_seed_below_kin_mean": "4.2889 (= 193/45)",
   "no_seed_beyond_2B": false,
   "separated_crop_better": true
  },
  "PHOENIX-2014": {
   "delta": "0.9111 (= 41/45)",
   "B": "0.9917 (= 119/120)",
   "twoB": "1.9833 (= 119/60)",
   "within_B": true,
   "max_crop_seed_below_kin_mean": "1.4111 (= 127/90)",
   "no_seed_beyond_2B": true,
   "separated_crop_better": false
  }
 },
 "(a) quantities on test (reported, no category)": {
  "CSL-Daily": {
   "delta": "3.7222 (= 67/18)",
   "B": "1.8917 (= 227/120)",
   "twoB": "3.7833 (= 227/60)",
   "within_B": false,
   "max_crop_seed_below_kin_mean": "4.1444 (= 373/90)",
   "no_seed_beyond_2B": false,
   "separated_crop_better": true
  },
  "PHOENIX-2014": {
   "delta": "1.1556 (= 52/45)",
   "B": "0.9917 (= 119/120)",
   "twoB": "1.9833 (= 119/60)",
   "within_B": false,
   "max_crop_seed_below_kin_mean": "1.7444 (= 157/90)",
   "no_seed_beyond_2B": true,
   "separated_crop_better": true
  }
 }
}
```

## Input runs

| run | dev | test | best epoch | flags |
|---|---|---|---|---|
| results/journal/20261207_cr_pBc_ps0_3M_frozen_csl_s0 | 46.5 | 46.0 | 39 | best dev epoch = last epoch (flagged, not extended) |
| results/journal/20261207_cr_pBc_ps0_3M_frozen_csl_s1 | 46.7 | 45.8 | 38 |  |
| results/journal/20261207_cr_pBc_ps0_3M_frozen_csl_s2 | 46.6 | 45.9 | 36 |  |
| results/journal/20261207_cr_pBc_ps1_3M_frozen_csl_s0 | 45.8 | 45.7 | 38 |  |
| results/journal/20261207_cr_pBc_ps1_3M_frozen_csl_s1 | 46.6 | 46.0 | 35 |  |
| results/journal/20261207_cr_pBc_ps1_3M_frozen_csl_s2 | 46.8 | 45.8 | 39 | best dev epoch = last epoch (flagged, not extended) |
| results/journal/20261207_cr_pBc_ps2_3M_frozen_csl_s0 | 47.3 | 47.0 | 36 |  |
| results/journal/20261207_cr_pBc_ps2_3M_frozen_csl_s1 | 47.3 | 46.9 | 37 |  |
| results/journal/20261207_cr_pBc_ps2_3M_frozen_csl_s2 | 47.7 | 47.2 | 39 | best dev epoch = last epoch (flagged, not extended) |
| results/journal/20261207_cr_pBc_ps0_3M_frozen_phoenix_s0 | 40.6 | 40.2 | 37 |  |
| results/journal/20261207_cr_pBc_ps0_3M_frozen_phoenix_s1 | 40.9 | 40.1 | 35 |  |
| results/journal/20261207_cr_pBc_ps0_3M_frozen_phoenix_s2 | 40.6 | 40.9 | 37 |  |
| results/journal/20261207_cr_pBc_ps1_3M_frozen_phoenix_s0 | 40.5 | 40.4 | 38 |  |
| results/journal/20261207_cr_pBc_ps1_3M_frozen_phoenix_s1 | 41.0 | 41.0 | 37 |  |
| results/journal/20261207_cr_pBc_ps1_3M_frozen_phoenix_s2 | 40.8 | 40.7 | 38 |  |
| results/journal/20261207_cr_pBc_ps2_3M_frozen_phoenix_s0 | 42.0 | 42.2 | 36 |  |
| results/journal/20261207_cr_pBc_ps2_3M_frozen_phoenix_s1 | 41.7 | 41.6 | 35 |  |
| results/journal/20261207_cr_pBc_ps2_3M_frozen_phoenix_s2 | 42.7 | 41.8 | 35 |  |
