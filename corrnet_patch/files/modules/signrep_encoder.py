"""End-to-end fine-tunable SignRep (Hiera-B) encoder for CorrNet.

Unlike the frozen-feature path (precomputed cache), this runs the SignRep Hiera encoder
INSIDE the training loop: raw video -> sliding 16-frame clips -> Hiera -> per-clip 768-d
feature sequence, with gradients flowing into the (last K) Hiera blocks.

Memory tactics:
- freeze all but the last `trainable_blocks` Hiera blocks: frozen blocks run as pure forward
  (their outputs don't require grad, so no activation graph is stored for them);
- gradient-checkpoint the per-clip forward in chunks of `clip_chunk`;
- batch_size 1 video at a time.

CorrNet feeds video normalised to [-1,1] (x/127.5-1); SignRep/Hiera expects ImageNet norm,
so we convert in-encoder.
"""
import sys
import torch
import torch.nn as nn
import torch.utils.checkpoint as cp

PROJ = "/path/to/repo"
SIGNREP = f"{PROJ}/SignRep"
SIGNREP_CKPT = f"{PROJ}/checkpoints/pretrained_encoders/signrep_ckpt.pt"
KINETICS_CKPT = f"{PROJ}/checkpoints/pretrained_encoders/kinetics_mae_hiera_base_16x224.pth"

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


def _build_signrep_model():
    sys.path.insert(0, SIGNREP)
    from models.final_models.FINAL_hiera_latent_model_head_v25_active import Model
    mp = {'ckpt_dir': None, 'backbone_params': {'drop_path_rate': 0.1, 'num_cls_tokens': 0},
          'out_dim': 768, 'mask_ratio': 0.0, 'init_weights': False,
          'cls_head_name': 'models.head_models.dict_head_v6_FINAL_thoughtful',
          'cls_head_params': {'latents_params': {'hidden_dim': 512, 'out_dim': 384}, 'total_frames': 16,
            'projection_params': {
                'full_body_angles': {'hidden_dim': None, 'output_dim': 44},
                'full_right_angles': {'hidden_dim': None, 'output_dim': 82},
                'full_left_angles': {'hidden_dim': None, 'output_dim': 82},
                'body_pose': {'hidden_dim': None, 'output_dim': 183},
                'right_pose': {'hidden_dim': None, 'output_dim': 63},
                'left_pose': {'hidden_dim': None, 'output_dim': 63},
                'body_dist': {'hidden_dim': None, 'output_dim': 792},
                'right_dist': {'hidden_dim': None, 'output_dim': 165},
                'left_dist': {'hidden_dim': None, 'output_dim': 165}}}}
    return Model(**mp)


class SignRepFinetuneEncoder(nn.Module):
    clip_based = True  # SLRModel uses a dedicated forward branch for these

    def __init__(self, init='signrep', window=16, stride=2, trainable_blocks=2,
                 clip_chunk=4, grad_ckpt=True, amp=True):
        super().__init__()
        self.model = _build_signrep_model()
        if init == 'signrep':
            sd = torch.load(SIGNREP_CKPT, map_location='cpu')['model']
            self.model.load_state_dict(sd, strict=False)
        elif init == 'kinetics':
            kck = torch.load(KINETICS_CKPT, map_location='cpu')
            kck = kck.get('model_state', kck.get('model', kck))
            self.model.backbone.load_state_dict(kck, strict=False)
        self.out_dim = 768
        self.window, self.stride, self.clip_chunk, self.grad_ckpt = window, stride, clip_chunk, grad_ckpt
        self.amp = amp  # bf16 autocast around the Hiera forward (CTC head stays fp32)

        # freeze everything, then unfreeze the last K Hiera blocks + the feature projection fc
        for p in self.model.parameters():
            p.requires_grad_(False)
        blocks = self.model.backbone.blocks
        self.n_trainable = 0
        for blk in list(blocks)[-trainable_blocks:]:
            for p in blk.parameters():
                p.requires_grad_(True); self.n_trainable += p.numel()
        for p in self.model.fc.parameters():
            p.requires_grad_(True)
        self.register_buffer("_mean", torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1, 1))
        self.register_buffer("_std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1, 1))

    def _feat(self, clips):
        # clips (n, C, 16, H, W) -> (n, 768); bf16 autocast for speed, fp32 features out
        outs = []
        for i in range(0, clips.shape[0], self.clip_chunk):
            ch = clips[i:i + self.clip_chunk]
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.amp):
                if self.grad_ckpt and self.training and self.n_trainable > 0:
                    f = cp.checkpoint(lambda c: self.model(c)['features'], ch, use_reentrant=False)
                else:
                    f = self.model(ch)['features']
            outs.append(f.float())
        return torch.cat(outs, 0)

    def forward(self, x, len_x):
        # x: (B, C, T, H, W) in CorrNet's [-1,1]; len_x: (B,) frame counts
        x = (x + 1.0) / 2.0                      # [-1,1] -> [0,1]
        x = (x - self._mean) / self._std         # -> ImageNet norm
        B = x.shape[0]
        feats, new_len = [], []
        for b in range(B):
            T = int(len_x[b]); v = x[b, :, :T]   # (C, T, H, W)
            if T < self.window:
                v = torch.cat([v, v[:, -1:].repeat(1, self.window - T, 1, 1)], dim=1); T = self.window
            starts = list(range(0, T - self.window + 1, self.stride))
            # guard: need N>=4 so post-K3-conv length (N-2) >= 2 -> BatchNorm1d works at batch_size 1
            if len(starts) < 4:
                starts = list(range(0, max(1, T - self.window + 1)))
                while len(starts) < 4:
                    starts.append(starts[-1])
            clips = torch.stack([v[:, s:s + self.window] for s in starts])  # (n,C,16,H,W)
            feats.append(self._feat(clips)); new_len.append(len(starts))
        Nmax = max(new_len)
        padded = torch.stack([torch.cat([f, f[-1:].repeat(Nmax - f.shape[0], 1)], 0) if f.shape[0] < Nmax else f
                              for f in feats])     # (B, Nmax, 768)
        return padded.permute(0, 2, 1), torch.LongTensor(new_len).to(x.device)  # (B,768,Nmax), clip lens
