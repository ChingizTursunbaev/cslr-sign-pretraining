"""E7: the conference paper's 3-block SignRep fine-tuning pipeline, runnable on LAB1.

Out-of-tree on purpose: CorrNet/ is never edited. A config selects this model with
    model: ft_slr.SignRepFTSLRModel
and loop/run_ft_experiment.sh puts corrnet_ext/ on PYTHONPATH before calling the unchanged
loop/run_experiment.sh, so CorrNet/main.py's import_class finds it (train and --phase test alike).

The model IS slr_network.SLRModel with c2d_type signrep_ft (CorrNet's modules/signrep_encoder.py: raw video ->
16-frame windows at signrep_stride -> Hiera-B -> fc -> head, last signrep_trainable_blocks blocks trainable).
The only addition: modules.signrep_encoder's checkpoint/code paths are hard-coded to the UNI tree, so they are
repointed to the machine file first (lora_slr.patch_machine_paths, tested in tests/test_lora.py). Importing
lora_slr also swaps utils.Optimizer for LoRAOptimizer, which hands any non-LoRA model to CorrNet's own optimizer
unchanged (tests/test_ft_slr.py checks that this model gets CorrNet's optimizer).
"""
import slr_network                       # CorrNet (main.py's directory is on sys.path)
from lora_slr import patch_machine_paths


class SignRepFTSLRModel(slr_network.SLRModel):
    def __init__(self, **kw):
        if kw.get("c2d_type") != "signrep_ft":
            raise ValueError("SignRepFTSLRModel needs c2d_type: signrep_ft (the Hiera-B fine-tuning pipeline)")
        if not kw.get("signrep_trainable_blocks"):
            raise ValueError("set signrep_trainable_blocks >= 1 (0 unfreezes every block in signrep_encoder)")
        patch_machine_paths()
        super().__init__(**kw)
