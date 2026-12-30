"""Minimal LoRA (Hu et al., 2021) for nn.Linear, written in-house (no peft dependency).

    y = W x + b + (alpha / r) * B (A x),   A: (r, in) kaiming-uniform,  B: (out, r) zeros

W and b stay frozen (they are the original module's own tensors, not copies); only A and B train.
B = 0 at init, so the wrapped model computes exactly what the original computes until the first
optimizer step. merge_lora() folds (alpha / r) B A into W and returns plain nn.Linear modules, so a
trained LoRA model can be checked against (or exported as) an ordinary model.
"""
import math
import re

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        if rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank, self.alpha, self.scaling = rank, alpha, alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))     # as in loralib (the LoRA authors' code)

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling

    def merged(self) -> nn.Linear:
        lin = nn.Linear(self.in_features, self.out_features, bias=self.base.bias is not None)
        with torch.no_grad():
            lin.weight.copy_(self.base.weight + self.scaling * (self.lora_B @ self.lora_A))
            if self.base.bias is not None:
                lin.bias.copy_(self.base.bias)
        return lin.to(self.base.weight.device)

    def extra_repr(self):
        return f"rank={self.rank}, alpha={self.alpha}"


def _set_child(root: nn.Module, name: str, new: nn.Module):
    parent, _, leaf = name.rpartition(".")
    setattr(root.get_submodule(parent) if parent else root, leaf, new)


def inject_lora(root: nn.Module, pattern: str, rank: int, alpha: float):
    """Wrap every nn.Linear whose qualified name (relative to root) fully matches `pattern`.
    Returns the sorted list of wrapped names; raises if nothing matched."""
    rx = re.compile(pattern)
    names = [n for n, m in root.named_modules() if isinstance(m, nn.Linear) and rx.fullmatch(n)]
    if not names:
        raise ValueError(f"no nn.Linear matches {pattern!r}")
    for n in names:
        _set_child(root, n, LoRALinear(root.get_submodule(n), rank, alpha))
    return sorted(names)


def lora_modules(root: nn.Module):
    return [(n, m) for n, m in root.named_modules() if isinstance(m, LoRALinear)]


def lora_parameters(root: nn.Module):
    return [p for _, m in lora_modules(root) for p in (m.lora_A, m.lora_B)]


def merge_lora(root: nn.Module):
    """In place: replace every LoRALinear under root by its merged nn.Linear. Returns root."""
    for n, m in lora_modules(root):
        _set_child(root, n, m.merged())
    return root
