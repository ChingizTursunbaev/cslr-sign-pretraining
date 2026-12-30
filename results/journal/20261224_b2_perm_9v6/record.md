# B2, registration section 3: 9 vs 6 permutation tests at the original settings

Written 2026-12-24T18:27:59+09:00 by scripts/b2_registered_extras.py (sha256 b2736d16ded9c053987dd277b69e6cc781fa76b1849c44a948842ac107ec9049), repository HEAD 0d70dcb66951884e60a1424c436d6f9fa56e4a88.
Exact two-sided permutation test on the absolute difference of means over all C(15,6) = 5,005 relabelings. Robustness to head-seed noise only: no registered decision uses it, no significance level. Pose and pixel arms differ here in objective, mask ratio and batching together (original settings).

## Result

```
{
 "CSL-Daily": {
  "Kin-Pix vs Sign-Pose (6 vs 9)": {
   "dev": {
    "pixel arm mean": 52.45,
    "Sign-Pose mean": 41.3444,
    "difference (pixel - pose)": 11.1056,
    "relabelings at least as extreme": 1,
    "relabelings": 5005,
    "p": 0.0001998001998001998,
    "every Sign-Pose run below every pixel run": true,
    "every Sign-Pose pretraining-seed mean below every pixel one": true
   },
   "test": {
    "pixel arm mean": 52.05,
    "Sign-Pose mean": 40.7222,
    "difference (pixel - pose)": 11.3278,
    "relabelings at least as extreme": 1,
    "relabelings": 5005,
    "p": 0.0001998001998001998,
    "every Sign-Pose run below every pixel run": true,
    "every Sign-Pose pretraining-seed mean below every pixel one": true
   }
  },
  "Sign-Pix vs Sign-Pose (6 vs 9)": {
   "dev": {
    "pixel arm mean": 53.2667,
    "Sign-Pose mean": 41.3444,
    "difference (pixel - pose)": 11.9222,
    "relabelings at least as extreme": 1,
    "relabelings": 5005,
    "p": 0.0001998001998001998,
    "every Sign-Pose run below every pixel run": true,
    "every Sign-Pose pretraining-seed mean below every pixel one": true
   },
   "test": {
    "pixel arm mean": 52.8667,
    "Sign-Pose mean": 40.7222,
    "difference (pixel - pose)": 12.1444,
    "relabelings at least as extreme": 1,
    "relabelings": 5005,
    "p": 0.0001998001998001998,
    "every Sign-Pose run below every pixel run": true,
    "every Sign-Pose pretraining-seed mean below every pixel one": true
   }
  }
 },
 "PHOENIX-2014": {
  "Kin-Pix vs Sign-Pose (6 vs 9)": {
   "dev": {
    "pixel arm mean": 43.3667,
    "Sign-Pose mean": 38.2111,
    "difference (pixel - pose)": 5.1556,
    "relabelings at least as extreme": 1,
    "relabelings": 5005,
    "p": 0.0001998001998001998,
    "every Sign-Pose run below every pixel run": true,
    "every Sign-Pose pretraining-seed mean below every pixel one": true
   },
   "test": {
    "pixel arm mean": 42.9,
    "Sign-Pose mean": 37.9556,
    "difference (pixel - pose)": 4.9444,
    "relabelings at least as extreme": 1,
    "relabelings": 5005,
    "p": 0.0001998001998001998,
    "every Sign-Pose run below every pixel run": true,
    "every Sign-Pose pretraining-seed mean below every pixel one": true
   }
  },
  "Sign-Pix vs Sign-Pose (6 vs 9)": {
   "dev": {
    "pixel arm mean": 44.6,
    "Sign-Pose mean": 38.2111,
    "difference (pixel - pose)": 6.3889,
    "relabelings at least as extreme": 1,
    "relabelings": 5005,
    "p": 0.0001998001998001998,
    "every Sign-Pose run below every pixel run": true,
    "every Sign-Pose pretraining-seed mean below every pixel one": true
   },
   "test": {
    "pixel arm mean": 43.75,
    "Sign-Pose mean": 37.9556,
    "difference (pixel - pose)": 5.7944,
    "relabelings at least as extreme": 1,
    "relabelings": 5005,
    "p": 0.0001998001998001998,
    "every Sign-Pose run below every pixel run": true,
    "every Sign-Pose pretraining-seed mean below every pixel one": true
   }
  }
 }
}
```

## Input runs

- results/journal/20261024_partC_pA_3M_frozen_csl_s0 (dev 53.0, test 51.8)
- results/journal/20261024_partC_pA_3M_frozen_csl_s1 (dev 52.4, test 51.3)
- results/journal/20261024_partC_pA_3M_frozen_csl_s2 (dev 53.1, test 52.6)
- results/journal/20261024_partC_pB_3M_frozen_csl_s0 (dev 51.6, test 52.1)
- results/journal/20261024_partC_pB_3M_frozen_csl_s1 (dev 51.9, test 51.9)
- results/journal/20261024_partC_pB_3M_frozen_csl_s2 (dev 52.3, test 52.4)
- results/journal/20261025_partC_pD_3M_frozen_csl_s0 (dev 41.9, test 41.2)
- results/journal/20261025_partC_pD_3M_frozen_csl_s1 (dev 41.4, test 40.9)
- results/journal/20261025_partC_pD_3M_frozen_csl_s2 (dev 41.4, test 40.8)
- results/journal/20261027_partC_pB_ps1_3M_frozen_csl_s0 (dev 54.6, test 53.4)
- results/journal/20261027_partC_pB_ps1_3M_frozen_csl_s1 (dev 53.8, test 53.0)
- results/journal/20261027_partC_pB_ps1_3M_frozen_csl_s2 (dev 55.4, test 54.4)
- results/journal/20261027_partC_pD_ps1_3M_frozen_csl_s0 (dev 41.1, test 41.1)
- results/journal/20261027_partC_pD_ps1_3M_frozen_csl_s1 (dev 41.0, test 40.6)
- results/journal/20261027_partC_pD_ps1_3M_frozen_csl_s2 (dev 40.4, test 40.1)
- results/journal/20261028_partC_pA_3M_frozen_phoenix_s0 (dev 43.8, test 43.2)
- results/journal/20261028_partC_pA_3M_frozen_phoenix_s1 (dev 43.8, test 43.5)
- results/journal/20261028_partC_pA_3M_frozen_phoenix_s2 (dev 43.3, test 42.4)
- results/journal/20261028_partC_pB_3M_frozen_phoenix_s0 (dev 43.8, test 42.4)
- results/journal/20261028_partC_pB_3M_frozen_phoenix_s1 (dev 43.8, test 43.5)
- results/journal/20261028_partC_pB_3M_frozen_phoenix_s2 (dev 44.3, test 43.3)
- results/journal/20261028_partC_pD_3M_frozen_phoenix_s0 (dev 37.7, test 38.2)
- results/journal/20261028_partC_pD_3M_frozen_phoenix_s1 (dev 38.3, test 37.3)
- results/journal/20261028_partC_pD_3M_frozen_phoenix_s2 (dev 38.7, test 38.5)
- results/journal/20261029_partC_pB_ps1_3M_frozen_phoenix_s0 (dev 44.5, test 44.2)
- results/journal/20261029_partC_pB_ps1_3M_frozen_phoenix_s1 (dev 46.0, test 45.1)
- results/journal/20261029_partC_pB_ps1_3M_frozen_phoenix_s2 (dev 45.2, test 44.0)
- results/journal/20261029_partC_pD_ps1_3M_frozen_phoenix_s0 (dev 37.9, test 37.5)
- results/journal/20261029_partC_pD_ps1_3M_frozen_phoenix_s1 (dev 37.3, test 37.0)
- results/journal/20261029_partC_pD_ps1_3M_frozen_phoenix_s2 (dev 38.0, test 37.9)
- results/journal/20261102_partC_pA_ps1_3M_frozen_csl_s0 (dev 51.8, test 52.5)
- results/journal/20261102_partC_pA_ps1_3M_frozen_csl_s1 (dev 52.1, test 51.6)
- results/journal/20261102_partC_pA_ps1_3M_frozen_csl_s2 (dev 52.3, test 52.5)
- results/journal/20261102_partC_pA_ps1_3M_frozen_phoenix_s0 (dev 43.0, test 42.8)
- results/journal/20261102_partC_pA_ps1_3M_frozen_phoenix_s1 (dev 43.2, test 42.7)
- results/journal/20261102_partC_pA_ps1_3M_frozen_phoenix_s2 (dev 43.1, test 42.8)
- results/journal/20261130_b2_pD_ps2_3M_frozen_csl_s0 (dev 41.8, test 40.6)
- results/journal/20261130_b2_pD_ps2_3M_frozen_csl_s1 (dev 41.5, test 40.6)
- results/journal/20261130_b2_pD_ps2_3M_frozen_csl_s2 (dev 41.6, test 40.6)
- results/journal/20261130_b2_pD_ps2_3M_frozen_phoenix_s0 (dev 38.9, test 38.7)
- results/journal/20261130_b2_pD_ps2_3M_frozen_phoenix_s1 (dev 38.7, test 37.8)
- results/journal/20261130_b2_pD_ps2_3M_frozen_phoenix_s2 (dev 38.4, test 38.7)
