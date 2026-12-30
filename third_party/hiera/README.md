# Vendored: facebookresearch/hiera (Apache-2.0, see LICENSE)

Unmodified copies of `hiera/{hiera,hiera_utils,hiera_mae,hfhub}.py` from
https://github.com/facebookresearch/hiera at commit b12b842542ee5c757fcfec8c41f6b56fcbe89b65
(fetched 2026-10-18). `__init__.py` is ours and empty (no import side effects).

sha256
  44b7efc44ca86e9df3b0682450bd2d98d6fb10d8be9d89be61ca492cc87dec94  hiera.py
  2e256cc22b27990a2b54e6a1bde1b9560eefef8dce67cf9b3f42bcab1953f3b6  hiera_utils.py
  f262c0d5965048c7c707cbbeae84df0cd629bc806504d720721980c94104e329  hiera_mae.py
  df0c12bdf44a575f734e5ee27b98adb27179218cda27d519d665f5fdc14f4354  hfhub.py

Used by scripts/pretrain_continue.py for the pixel-MAE loss (MaskedAutoencoderHiera.forward_loss:
normalized-pixel MSE on masked tokens, every 2nd frame as target). Do not edit these files.
