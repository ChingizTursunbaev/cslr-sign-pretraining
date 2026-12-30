"""L1: CorrNet SLRModel with LoRA on the attention projections of every Hiera block.

Out-of-tree on purpose: CorrNet/ is never edited (it is the training code both research loops import,
and the project settings deny edits to it). A config selects this model with
    model: lora_slr.LoRASLRModel
and loop/run_lora_experiment.sh puts corrnet_ext/ on PYTHONPATH before calling the unchanged
loop/run_experiment.sh, so CorrNet/main.py's import_class finds it (train and --phase test alike).

The pipeline is the paper's 3-block fine-tuning pipeline (c2d_type signrep_ft, i.e. CorrNet's
modules/signrep_encoder.py: raw video -> 16-frame windows at signrep_stride -> Hiera-B -> fc -> head),
with ONE difference: instead of unfreezing the last k Hiera blocks, every original encoder weight is
frozen and rank-r LoRA is added to attn.qkv and attn.proj of all 24 blocks. As in the 3-block runs,
the SignRep projection fc (LayerNorm + Linear 768x768) stays trainable for both arms (for the
Kinetics arm it is freshly initialized there too), and the CorrNet head trains as usual.

Two runtime patches, both applied only in a process that imports this module:
  1. modules.signrep_encoder's checkpoint/code paths are hard-coded to the UNI tree; they are
     repointed to the machine file (configs/machine/$JOURNAL_MACHINE.yaml, default lab1).
  2. utils.Optimizer is replaced by LoRAOptimizer: for a LoRASLRModel it builds Adam with two
     parameter groups (LoRA tensors at optimizer_args.lora_lr, every other trainable tensor at
     base_lr; same weight decay and the same MultiStepLR milestones/gamma for both). Any other
     model gets CorrNet's optimizer unchanged.
"""
import os
import re

import torch
import yaml

import slr_network                       # CorrNet (main.py's directory is on sys.path)
import utils
from utils.optimizer import Optimizer as _CorrNetOptimizer
from lora import inject_lora, lora_parameters

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_TARGETS = "attn.qkv,attn.proj"


def patch_machine_paths(machine=None):
    """Repoint modules.signrep_encoder's UNI paths to this machine's (read at call time by it)."""
    import modules.signrep_encoder as se
    machine = machine or os.environ.get("JOURNAL_MACHINE", "lab1")
    with open(os.path.join(REPO, "configs", "machine", f"{machine}.yaml")) as f:
        m = yaml.safe_load(f)
    paths = {"SIGNREP": os.path.join(m["root"], "SignRep"),
             "SIGNREP_CKPT": m["checkpoints"]["signrep"],
             "KINETICS_CKPT": m["checkpoints"]["kinetics_mae"]}
    for k, p in paths.items():
        if not os.path.exists(p):
            raise FileNotFoundError(f"{k}: {p} (from configs/machine/{machine}.yaml) does not exist")
        setattr(se, k, p)
    return paths


class LoRASLRModel(slr_network.SLRModel):
    def __init__(self, lora_rank=8, lora_alpha=8.0, lora_targets=DEFAULT_TARGETS, lora_train_fc=True,
                 encoder_clip_chunk=4, **kw):
        if kw.get("c2d_type") != "signrep_ft":
            raise ValueError("LoRASLRModel needs c2d_type: signrep_ft (the Hiera-B fine-tuning pipeline)")
        if kw.get("signrep_trainable_blocks") != 0:
            raise ValueError("set signrep_trainable_blocks: 0 - LoRA replaces unfreezing whole blocks")
        patch_machine_paths()
        super().__init__(**kw)
        enc = self.conv2d
        # signrep_trainable_blocks 0 unfreezes ALL blocks inside SignRepFinetuneEncoder (list[-0:] is the
        # whole list), so freeze the whole SignRep model here, then re-enable fc as in the 3-block recipe
        for p in enc.model.parameters():
            p.requires_grad_(False)
        for p in enc.model.fc.parameters():
            p.requires_grad_(bool(lora_train_fc))
        targets = [t.strip() for t in lora_targets.split(",") if t.strip()]
        pattern = r"blocks\.\d+\.(?:" + "|".join(re.escape(t) for t in targets) + ")"
        self.lora_names = inject_lora(enc.model.backbone, pattern, int(lora_rank), float(lora_alpha))
        # > 0 sends SignRepFinetuneEncoder._feat down its gradient-checkpointing branch (if encoder_grad_ckpt)
        enc.n_trainable = sum(p.numel() for p in lora_parameters(enc))
        # windows per encoder call (and per checkpoint segment); CorrNet's default 4 is what the 3-block runs
        # used. It only batches the same per-window computation (drop path is per sample), so it changes
        # speed and memory, not the model.
        enc.clip_chunk = int(encoder_clip_chunk)

    def param_counts(self):
        """Parameter counts (elements). 'head' = every trainable tensor outside the SignRep model;
        'unused' = SignRep's pretraining heads (cls_head, active_head): built and loaded, never read by
        CorrNet (only 'features' is), so 'total' (= everything the forward uses) leaves them out."""
        enc = self.conv2d.model
        lora = {id(p) for p in lora_parameters(enc)}
        fc = {id(p) for p in enc.fc.parameters()}
        in_enc = {id(p) for p in enc.parameters()}
        unused = {id(p) for mod in (enc.cls_head, enc.active_head) for p in mod.parameters()}
        c = {"lora": 0, "fc": 0, "head": 0, "frozen": 0, "total": 0, "unused": 0}
        for p in self.parameters():
            n = p.numel()
            if id(p) in unused:
                assert not p.requires_grad
                c["unused"] += n
                continue
            c["total"] += n
            if not p.requires_grad:
                c["frozen"] += n
            elif id(p) in lora:
                c["lora"] += n
            elif id(p) in fc:
                c["fc"] += n
            else:
                assert id(p) not in in_enc, "unexpected trainable encoder tensor"
                c["head"] += n
        c["trainable"] = c["lora"] + c["fc"] + c["head"]
        return c

    def optimizer_param_groups(self, lora_lr):
        lora = lora_parameters(self.conv2d)
        ids = {id(p) for p in lora}
        rest = [p for p in self.parameters() if p.requires_grad and id(p) not in ids]
        return [{"params": rest}, {"params": lora, "lr": float(lora_lr)}]


class LoRAOptimizer(_CorrNetOptimizer):
    def __init__(self, model, optim_dict):
        if not isinstance(model, LoRASLRModel):
            super().__init__(model, optim_dict)
            return
        if "lora_lr" not in optim_dict:
            raise ValueError("a LoRASLRModel config needs optimizer_args.lora_lr")
        if optim_dict["optimizer"] != "Adam":
            raise ValueError("LoRAOptimizer supports Adam only (the paper's recipe)")
        self.optim_dict = optim_dict
        self.optimizer = torch.optim.Adam(model.optimizer_param_groups(optim_dict["lora_lr"]),
                                          lr=optim_dict["base_lr"], weight_decay=optim_dict["weight_decay"])
        self.scheduler = self.define_lr_scheduler(self.optimizer, optim_dict["step"])


utils.Optimizer = LoRAOptimizer          # main.py calls utils.Optimizer(model, optimizer_args) after importing the model
