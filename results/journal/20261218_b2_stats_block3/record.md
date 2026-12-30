# B2 statistics, block 3 (runs of 20261130)

Written 2026-12-18T03:02:16+09:00 by scripts/b2_stats.py (sha256 7e6049086a5a9c31584a61f12675fcd319b8eff60f3e5aaac814b708e336c1ca), commit df88def35f2687205e1f393edb3dc303fe5afc8c.
Registered rules: prereg/b2_matched_settings_OSF.md + Addenda 1-3 (crop arm: Addendum 2). Dev decides; test reported.
Permutation p: robustness to head-seed noise only, no significance level.

## Result

```
{
 "NEW-SEED CHECK": "passed (all 8 new frozen SignRep runs within the limits)",
 "fractions": {
  "p10": {
   "frozen SignRep dev": [
    54.8,
    54.5,
    54.4,
    56.2,
    55.0
   ],
   "rescaled ResNet18 dev": [
    54.6,
    54.0,
    54.7,
    55.6,
    54.5
   ],
   "frozen SignRep test": [
    54.3,
    54.9,
    53.6,
    55.1,
    54.9
   ],
   "rescaled ResNet18 test": [
    54.1,
    54.4,
    54.8,
    54.5,
    54.2
   ],
   "mean dev SignRep / ResNet18": [
    "54.9800 (= 2749/50)",
    "54.6800 (= 1367/25)"
   ],
   "category (dev, decides)": "NO DETECTABLE DIFFERENCE",
   "permutation dev (5 vs 5)": {
    "diff": 0.3,
    "p": 0.5238,
    "relabelings": 252
   },
   "separation on test (reported)": "NO DETECTABLE DIFFERENCE",
   "permutation test (5 vs 5)": {
    "diff": 0.16,
    "p": 0.6587,
    "relabelings": 252
   }
  },
  "p15": {
   "frozen SignRep dev": [
    49.9,
    49.0,
    48.3,
    50.2,
    48.7
   ],
   "rescaled ResNet18 dev": [
    47.0,
    48.1,
    47.0,
    46.9,
    47.6
   ],
   "frozen SignRep test": [
    49.6,
    48.7,
    48.8,
    50.3,
    49.9
   ],
   "rescaled ResNet18 test": [
    47.3,
    47.7,
    47.2,
    47.4,
    48.3
   ],
   "mean dev SignRep / ResNet18": [
    "49.2200 (= 2461/50)",
    "47.3200 (= 1183/25)"
   ],
   "category (dev, decides)": "END-TO-END AHEAD",
   "permutation dev (5 vs 5)": {
    "diff": 1.9,
    "p": 0.0079,
    "relabelings": 252
   },
   "separation on test (reported)": "END-TO-END AHEAD",
   "permutation test (5 vs 5)": {
    "diff": 1.88,
    "p": 0.0079,
    "relabelings": 252
   }
  },
  "p20": {
   "frozen SignRep dev": [
    47.3,
    46.2,
    45.8,
    46.1,
    46.6
   ],
   "rescaled ResNet18 dev": [
    42.2,
    42.5,
    42.4,
    42.8,
    42.4
   ],
   "frozen SignRep test": [
    47.0,
    47.1,
    45.8,
    46.0,
    46.1
   ],
   "rescaled ResNet18 test": [
    42.7,
    43.2,
    42.6,
    42.8,
    42.5
   ],
   "mean dev SignRep / ResNet18": [
    "46.4000 (= 232/5)",
    "42.4600 (= 2123/50)"
   ],
   "category (dev, decides)": "END-TO-END AHEAD",
   "permutation dev (5 vs 5)": {
    "diff": 3.94,
    "p": 0.0079,
    "relabelings": 252
   },
   "separation on test (reported)": "END-TO-END AHEAD",
   "permutation test (5 vs 5)": {
    "diff": 3.64,
    "p": 0.0079,
    "relabelings": 252
   }
  }
 },
 "published-recipe 10% rule": {
  "published ResNet18 10% dev (seeds 0-2)": [
   57.9,
   58.5,
   57.7
  ],
  "A100 frozen SignRep 10% dev (seeds 0-4)": [
   54.8,
   54.5,
   54.4,
   56.2,
   55.0
  ],
  "outcome": "LEAD KEPT (every new SignRep seed below every published ResNet18 seed)",
  "permutation dev (5 vs 3)": {
   "diff": -3.0533,
   "p": 0.0179,
   "relabelings": 56
  }
 }
}
```

## Input runs

| run | dev | test | best epoch | flags |
|---|---|---|---|---|
| results/journal/20261130_b2e_signrep_frozen_p10_csl_s0 | 54.8 | 54.3 | 27 |  |
| results/journal/20261130_b2e_signrep_frozen_p10_csl_s1 | 54.5 | 54.9 | 33 |  |
| results/journal/20261130_b2e_signrep_frozen_p10_csl_s2 | 54.4 | 53.6 | 25 |  |
| results/journal/20261130_b2e_signrep_frozen_p10_csl_s3 | 56.2 | 55.1 | 19 |  |
| results/journal/20261130_b2e_signrep_frozen_p10_csl_s4 | 55.0 | 54.9 | 35 |  |
| results/journal/20261130_b2e_signrep_frozen_p15_csl_s0 | 49.9 | 49.6 | 27 |  |
| results/journal/20261130_b2e_signrep_frozen_p15_csl_s1 | 49.0 | 48.7 | 28 |  |
| results/journal/20261130_b2e_signrep_frozen_p15_csl_s2 | 48.3 | 48.8 | 24 |  |
| results/journal/20261130_b2e_resnet18_e2e_rescale_p10_csl_s0 | 54.6 | 54.1 | 38 |  |
| results/journal/20261130_b2e_resnet18_e2e_rescale_p10_csl_s1 | 54.0 | 54.4 | 39 | best dev epoch = last epoch (flagged, not extended) |
| results/journal/20261130_b2e_resnet18_e2e_rescale_p10_csl_s2 | 54.7 | 54.8 | 37 |  |
| results/journal/20261130_b2e_resnet18_e2e_rescale_p10_csl_s3 | 55.6 | 54.5 | 38 |  |
| results/journal/20261130_b2e_resnet18_e2e_rescale_p10_csl_s4 | 54.5 | 54.2 | 39 | best dev epoch = last epoch (flagged, not extended) |
| results/journal/20261017_e1a_signrep_frozen_p15_s3 | 50.2 | 50.3 | 26 |  |
| results/journal/20261017_e1a_signrep_frozen_p15_s4 | 48.7 | 49.9 | 37 |  |
| results/journal/20261130_b2e_resnet18_e2e_rescale_p15_csl_s0 | 47.0 | 47.3 | 39 | best dev epoch = last epoch (flagged, not extended) |
| results/journal/20261130_b2e_resnet18_e2e_rescale_p15_csl_s1 | 48.1 | 47.7 | 38 |  |
| results/journal/20261130_b2e_resnet18_e2e_rescale_p15_csl_s2 | 47.0 | 47.2 | 38 |  |
| results/journal/20261130_b2e_resnet18_e2e_rescale_p15_csl_s3 | 46.9 | 47.4 | 35 |  |
| results/journal/20261130_b2e_resnet18_e2e_rescale_p15_csl_s4 | 47.6 | 48.3 | 38 |  |
| results/journal/20261017_e1c_signrep_frozen_p20_s0 | 47.3 | 47.0 | 22 |  |
| results/journal/20261017_e1c_signrep_frozen_p20_s1 | 46.2 | 47.1 | 24 |  |
| results/journal/20261017_e1c_signrep_frozen_p20_s2 | 45.8 | 45.8 | 35 |  |
| results/journal/20261017_e1c_signrep_frozen_p20_s3 | 46.1 | 46.0 | 29 |  |
| results/journal/20261017_e1c_signrep_frozen_p20_s4 | 46.6 | 46.1 | 33 |  |
| results/journal/20261130_b2e_resnet18_e2e_rescale_p20_csl_s0 | 42.2 | 42.7 | 38 |  |
| results/journal/20261130_b2e_resnet18_e2e_rescale_p20_csl_s1 | 42.5 | 43.2 | 36 |  |
| results/journal/20261130_b2e_resnet18_e2e_rescale_p20_csl_s2 | 42.4 | 42.6 | 39 | best dev epoch = last epoch (flagged, not extended) |
| results/journal/20261130_b2e_resnet18_e2e_rescale_p20_csl_s3 | 42.8 | 42.8 | 39 | best dev epoch = last epoch (flagged, not extended) |
| results/journal/20261130_b2e_resnet18_e2e_rescale_p20_csl_s4 | 42.4 | 42.5 | 39 | best dev epoch = last epoch (flagged, not extended) |
