# Note (2026-12-03; the record itself is not edited)

The field rule.extent in checks.json reads "union over all frames": that label was hard-coded in the code of 2026-12-02. This run used
the percentile extent (2nd-98th percentiles per coordinate; --extent-pct 2 98), as the folder name says. The field
commit (742d932) names the repository HEAD at run time, before scripts/cr_signer_crop.py was committed; the code that
produced this record is the working copy of 2026-12-02, whose box rule equals the committed one (f0cd427, with the
percentile option added in e5b01ad). The margin-0.25 run uses the rule registered on 2026-12-03; the final record
results/journal/20261203_cr_crop_checks_final has byte-identical boxes.tsv.
