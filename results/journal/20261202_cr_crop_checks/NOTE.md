# Superseded (kept, not deleted)

This first check run used a box placement with a bug: when the square was larger than the frame along an axis, it
kept the box-centred position, so it cut frame rows on one side while padding more than the excess on the other
(seen in contact_sheets/-08ZGCviCm4_9-5-rgb_front.png: black band at the bottom). Fixed in scripts/cr_signer_crop.py
on 2026-12-02 (tests/test_cr_crop.py); the corrected record is results/journal/20261202_cr_crop_checks_r2/.
sensitivity_margin_0.25/ is incomplete (the run was stopped when the bug was found).
