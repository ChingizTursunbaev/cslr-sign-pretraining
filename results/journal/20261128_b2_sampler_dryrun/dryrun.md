# B2 sampler dry run (CPU, first 2 batches per run; scripts/b2_sampler_dryrun.py)

## pBm seed 0 (Sign-Pix-M)
argv (+ fixed runner flags): `--corpus how2sign --objective pixel --mask-ratio 0.8 --pixel-pairs --seed 0`; corpus clips 26051; steps 93750; videos per batch 16; mask ratio argument 0.8
- batch 0: tensor [16, 2, 3, 16, 224, 224] -> flattened [32, 3, 16, 224, 224]; 16 distinct clips x 2 windows; both windows re-drawn identically: True; mask units kept [78] of 392 per window -> realised mask ratio 0.8010; e.g. clip EhkIOccpxGw_1-5-rgb_front.mp4 (draw 0): window 0 frames 57..105, window 1 frames 55..103
- batch 1: tensor [16, 2, 3, 16, 224, 224] -> flattened [32, 3, 16, 224, 224]; 16 distinct clips x 2 windows; both windows re-drawn identically: True; mask units kept [78] of 392 per window -> realised mask ratio 0.8010; e.g. clip FqtRy8RJa7E_11-3-rgb_front.mp4 (draw 16): window 0 frames 71..119, window 1 frames 61..109

## pAm seed 0 (Kin-Pix-M)
argv (+ fixed runner flags): `--corpus kinetics --objective pixel --mask-ratio 0.8 --pixel-pairs --seed 0`; corpus clips 20163; steps 93750; videos per batch 16; mask ratio argument 0.8
- batch 0: tensor [16, 2, 3, 16, 224, 224] -> flattened [32, 3, 16, 224, 224]; 16 distinct clips x 2 windows; both windows re-drawn identically: True; mask units kept [78] of 392 per window -> realised mask ratio 0.8010; e.g. clip -WofkWIARvs_000004_000014.mp4 (draw 0): window 0 frames 150..210, window 1 frames 143..203
- batch 1: tensor [16, 2, 3, 16, 224, 224] -> flattened [32, 3, 16, 224, 224]; 16 distinct clips x 2 windows; both windows re-drawn identically: True; mask units kept [78] of 392 per window -> realised mask ratio 0.8010; e.g. clip a9VTzmYh7HY_000003_000013.mp4 (draw 16): window 0 frames 183..243, window 1 frames 158..218

## P-D seed 2 (Sign-Pose)
argv (+ fixed runner flags): `--corpus how2sign --objective signrep --reg-norm mean --seed 2`; corpus clips 26051; steps 93750; videos per batch 16; mask ratio argument 0.8
- batch 0: tensor [16, 2, 3, 16, 224, 224] -> flattened [32, 3, 16, 224, 224]; 16 distinct clips x 2 windows; both windows re-drawn identically: True; mask units kept [78] of 392 per window -> realised mask ratio 0.8010; e.g. clip 5luHDO0IMx4_3-5-rgb_front.mp4 (draw 0): window 0 frames 8..56, window 1 frames 18..66
- batch 1: tensor [16, 2, 3, 16, 224, 224] -> flattened [32, 3, 16, 224, 224]; 16 distinct clips x 2 windows; both windows re-drawn identically: True; mask units kept [78] of 392 per window -> realised mask ratio 0.8010; e.g. clip 5ok8y3eheq8_8-1-rgb_front.mp4 (draw 16): window 0 frames 6..54, window 1 frames 12..60
