# Published CSL-Daily 15% runs, per seed (seeds 0-2)

Written by `scripts/record_p15_published.py`. Used with the new seeds 3-4 (E1a/E1b metrics.json) for the exact 5 vs 5 permutation test at 15%.

| arm | seed | dev | test | best epoch | host / GPU | source |
|---|---|---|---|---|---|---|
| signrep | 0 | 50.20 | 49.40 | 35 | LAB2 / RTX 4090 | run family p154090_signrep_s0, values transcribed by the human 2026-11-02 |
| signrep | 1 | 49.50 | 49.20 | 28 | LAB2 / RTX 4090 | run family p154090_signrep_s1, values transcribed by the human 2026-11-02 |
| signrep | 2 | 49.20 | 49.30 | 20 | LAB2 / RTX 4090 | run family p154090_signrep_s2, values transcribed by the human 2026-11-02 |
| resnet18 | 0 | 50.00 | 49.90 | 35 | LAB1 / A100 80GB | /path/to/repo/logs/rn18_p15_s0_a100 (training), /path/to/repo/logs/rn18_p15_s0_a100_eval (test eval of _best_model.pt) |
| resnet18 | 1 | 50.40 | 50.00 | 36 | LAB1 / A100 80GB | /path/to/repo/logs/rn18_p15_s1_a100 (training), /path/to/repo/logs/rn18_p15_s1_a100_eval (test eval of _best_model.pt) |
| resnet18 | 2 | 49.80 | 50.30 | 35 | LAB1 / A100 80GB | /path/to/repo/logs/rn18_p15_s2_a100 (training), /path/to/repo/logs/rn18_p15_s2_a100_eval (test eval of _best_model.pt) |

| arm | split | mean +- sample std (seeds 0-2) | camera-ready | match |
|---|---|---|---|---|
| signrep | dev | 49.63 +- 0.51 | 49.63 +- 0.51 | yes |
| signrep | test | 49.30 +- 0.10 | 49.30 +- 0.10 | yes |
| resnet18 | dev | 50.07 +- 0.31 | 50.07 +- 0.31 | yes |
| resnet18 | test | 50.07 +- 0.21 | 50.07 +- 0.21 | yes |
