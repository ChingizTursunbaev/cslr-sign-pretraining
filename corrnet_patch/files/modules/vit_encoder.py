import torch
import torch.nn as nn


class DinoV2Encoder(nn.Module):
    """Per-frame ViT-S/14 (DINOv2) encoder, drop-in for modules.resnet in SLRModel.

    Accepts (B, C, T, H, W) like the inflated ResNet and returns (B*T, out_dim)
    framewise pooled features. The correlation modules of CorrNet do not exist in
    this encoder; both the generic-init and sign-init ViT arms therefore share the
    exact same architecture, which is what makes their comparison isolate the
    pretraining data and nothing else.

    init_path=None  -> timm pretrained DINOv2-S/14 (LVD-142M, generic SSL)
    init_path=<pth> -> load external ViT-S/14 state dict (e.g. SHuBERT's
                       sign-video-adapted DINOv2) on top of the same skeleton.
    """

    def __init__(self, init_path=None, grad_ckpt=True, img_size=224, freeze=False):
        super().__init__()
        import timm
        # reg4 variant: SHuBERT's sign-adapted checkpoints contain register tokens,
        # so BOTH arms use the registers skeleton to keep architectures identical.
        self.vit = timm.create_model(
            'vit_small_patch14_reg4_dinov2.lvd142m',
            pretrained=True,  # always start from the official skeleton+weights,
            num_classes=0,    # external init below overrides matched tensors
            img_size=img_size,
        )
        self.out_dim = self.vit.num_features  # 384
        self.fc = nn.Identity()  # parity with resnet18().fc = Identity()
        if init_path is not None:
            self._load_external(init_path)
        self.frozen = freeze
        if freeze:
            # frozen feature-extractor ablation: no backprop into the ViT, and the
            # ViT stays in eval mode permanently (deterministic features, no
            # stochastic depth) regardless of the outer model.train() calls.
            for p in self.vit.parameters():
                p.requires_grad_(False)
            self.vit.eval()
        elif grad_ckpt:
            self.vit.set_grad_checkpointing(True)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.vit.eval()
        return self

    def forward_features_frozen(self, x):
        with torch.no_grad():
            return self.vit(x)

    def _load_external(self, init_path):
        sd = torch.load(init_path, map_location='cpu')
        for container_key in ('state_dict', 'model', 'teacher', 'student'):
            if isinstance(sd, dict) and container_key in sd and isinstance(sd[container_key], dict):
                sd = sd[container_key]
        sd = {k.replace('module.', '').replace('backbone.', ''): v for k, v in sd.items()}
        if 'register_tokens' in sd:  # official dinov2 name -> timm name
            sd['reg_token'] = sd.pop('register_tokens')
        # pos_embed length differs when the source trained at another resolution;
        # interpolate to our grid instead of dropping it.
        own = self.vit.state_dict()
        if 'pos_embed' in sd and sd['pos_embed'].shape != own['pos_embed'].shape:
            sd['pos_embed'] = self._resize_pos_embed(sd['pos_embed'], own['pos_embed'])
        missing, unexpected = self.vit.load_state_dict(sd, strict=False)
        n_loaded = len([k for k in sd if k in own and sd[k].shape == own[k].shape])
        print(f"[DinoV2Encoder] external init {init_path}: "
              f"loaded={n_loaded} missing={len(missing)} unexpected={len(unexpected)}")
        if n_loaded < 50:
            raise RuntimeError(
                f"external init only matched {n_loaded} tensors - key mapping is wrong, refusing to continue")

    @staticmethod
    def _resize_pos_embed(src, dst_like):
        """Interpolate ViT pos_embed between grids, handling 0-or-1 token prefixes on
        either side (e.g. SHuBERT: CLS + 15x15 grid; timm reg4: patch-only 16x16 grid)."""
        import math
        import torch.nn.functional as F

        def split(t):
            n = t.shape[1]
            if int(math.isqrt(n)) ** 2 == n:          # pure grid
                return t[:, :0], t[:, :]
            assert int(math.isqrt(n - 1)) ** 2 == n - 1, f"cannot infer grid from {n} tokens"
            return t[:, :1], t[:, 1:]                  # CLS + grid

        src_prefix, src_grid = split(src)
        dst_prefix, dst_grid = split(dst_like)
        gs_src = int(math.isqrt(src_grid.shape[1]))
        gs_dst = int(math.isqrt(dst_grid.shape[1]))
        grid = src_grid.reshape(1, gs_src, gs_src, -1).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, size=(gs_dst, gs_dst), mode='bicubic', align_corners=False)
        grid = grid.permute(0, 2, 3, 1).reshape(1, gs_dst * gs_dst, -1)
        if dst_prefix.shape[1] == 0:
            return grid
        prefix = src_prefix if src_prefix.shape[1] == dst_prefix.shape[1] else dst_prefix
        return torch.cat([prefix, grid], dim=1)

    def forward(self, x):
        # x: (B, C, T, H, W) -> per-frame ViT -> (B*T, out_dim)
        B, C, T, H, W = x.shape
        x = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        if self.frozen:
            return self.forward_features_frozen(x)
        return self.vit(x)
