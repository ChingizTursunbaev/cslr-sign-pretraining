# B2, registration section 2: Sign-Pose seed 2, training loss over the first 50k clips

Written 2026-12-24T18:27:59+09:00 by scripts/b2_registered_extras.py (sha256 b2736d16ded9c053987dd277b69e6cc781fa76b1849c44a948842ac107ec9049), repository HEAD 0d70dcb66951884e60a1424c436d6f9fa56e4a88.
Descriptive. Mean of the logged training loss (one point every 20 steps, 640 clips) over the points with clips <= 50,000.

## Result

```
{
 "seed 0": {
  "run": "results/journal/20261022_pretrain_pD_how2sign_regmean_3M_s0",
  "log points": 78,
  "first / last clips": [
   640,
   49920
  ],
  "mean total loss": 6.0197,
  "mean weighted pose loss": 5.4956
 },
 "seed 1": {
  "run": "results/journal/20261023_pretrain_pD_how2sign_regmean_3M_s1",
  "log points": 78,
  "first / last clips": [
   640,
   49920
  ],
  "mean total loss": 6.0494,
  "mean weighted pose loss": 5.5241
 },
 "seed 2": {
  "run": "results/journal/20261130_pretrain_pD_how2sign_regmean_3M_s2",
  "log points": 78,
  "first / last clips": [
   640,
   49920
  ],
  "mean total loss": 6.023,
  "mean weighted pose loss": 5.5076
 }
}
```

## Input runs

- results/journal/20261022_pretrain_pD_how2sign_regmean_3M_s0/train/train_log.jsonl
- results/journal/20261023_pretrain_pD_how2sign_regmean_3M_s1/train/train_log.jsonl
- results/journal/20261130_pretrain_pD_how2sign_regmean_3M_s2/train/train_log.jsonl
