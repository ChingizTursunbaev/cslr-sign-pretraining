# Decision criterion for seed comparisons (human decision 2026-12-03) - r2

Replaces results/journal/20261203_decision_criterion_note.md (kept), which misquoted the E6 records.

From 2026-12-03 the manuscript and the working documents use one criterion for every comparison of two arms over
seeds: a difference is claimed only with complete seed separation (every seed of one arm better than every seed of
the other); otherwise the result is "no detectable difference". The exact two-sided permutation p is always reported;
no significance level (alpha) is used. This is the registered Block E criterion of B2.

Historical records keep their original wording and are not edited (project rule: results are never overwritten):
- results/journal/E6b_stats.md: PHOENIX-2014 5%, pre-registered 2026-10-25 with alpha 0.05 ("significantly better").
- results/journal/E6_stats.md, E6_p15_exact.md: CSL-Daily 15%/20% (Welch p at 15% in E6_stats.md, exact permutation p
  at 20% and, in E6_p15_exact.md, at 15%; STATUS.md's record of 2026-10-20 reads "No significant difference between the
  arms"); these tests are
  post hoc (scripts/e6_stats.py committed 2026-10-17 22:54, after the 15% runs and after the first 20% run started at
  21:20; it fixes the tests but no decision rule).
- results/journal/partC_stats*.md: "alpha 0.05" in the method line; "not pre-registered (unlike E6/E6b)" is wrong for E6.

No claim changes under the new criterion (checked 2026-12-03):
- CSL-Daily 15% and 20% (E6): seeds not separated on dev or test -> no detectable difference (as before).
- PHOENIX-2014 5% (E6b): every ResNet18 seed better on dev and test, p = 0.0079 -> end-to-end better (as before).
- Fine-tuned SignRep vs ResNet18 (E7), temporal-augmentation controls (E8, E9), head study (H1): every claimed
  difference has complete seed separation (as stated in the text); the 10% level case is descriptive.
- 53.7 h attribution: Sign-Pose vs both pixel arms completely separated (dev and test); Sign-Pix vs Kin-Pix not
  separated and not claimed.
- Table 4's bold/underline marking at 15% and 20% is unchanged.
