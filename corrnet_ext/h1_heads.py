"""H1: two more recognition heads for the frozen-feature comparison (spec: docs/H1_heads_spec.md).

Out-of-tree on purpose, like lora_slr.py: CorrNet/ is never edited. A config selects a head with
    model: h1_heads.TLPSLRModel          or          model: h1_heads.TransformerSLRModel
and loop/run_h1_experiment.sh puts corrnet_ext/ on PYTHONPATH before calling the unchanged loop/run_experiment.sh.
Both heads take the cached frozen features (c2d_type none, feature_dim 768); nothing else in the pipeline changes.

TLPSLRModel: CorrNet's SLRModel with TLP's temporal module (Hu et al., "Temporal Lift Pooling for Continuous Sign
  Language Recognition", ECCV 2022; official code github.com/hulianyuyy/Temporal-Lift-Pooling @ 21be215, which ships no
  license, so it is reimplemented here, not copied): conv_type 2 (K5, P2, K5, P2) with both P2 max-pool layers replaced
  by Temporal_LiftPool, plus TLP's two auxiliary losses (loss_weights Cu, Cp). The VAC/SMKD losses, BiLSTM and shared
  weight-normalised classifier stay as in our frozen configs. Frozen features need two adaptations
  (docs/H1_heads_spec.md): (1) PADDING: TLP's (and CorrNet's) VIDEO collate pads every sequence with 6 copies of its
  first frame and 6 + (round-up-to-4) copies of its last, so that K5-P2-K5-P2 returns ceil(L/4) steps; CorrNet's FEATURE
  collate pads nothing (fine for our K3 head). forward() applies the video collate's padding to the features, per sample
  and with the same formula. Without it, 81 of 18,401 CSL-Daily train sequences reach length <= 0 and the BiLSTM fails.
  (2) CTCLoss(zero_infinity=True): even padded, 29 train videos (0 dev / test) are shorter than their CTC target; their
  CTC term is zeroed instead of CorrNet's inf guard skipping the whole batch (and the batch partner with it).
  An odd-length input to a lift-pool drops its last step (= MaxPool1d's floor); with (1) it never happens.

TransformerSLRModel: a generic Transformer-encoder CTC head, no temporal convolution, no BiLSTM, no VAC/SMKD:
  Linear(768 -> d_model) + sinusoidal positions -> pre-LN TransformerEncoder (padding mask from the lengths) ->
  LayerNorm -> Linear classifier; SeqCTC only. Frame rate unchanged (no downsampling), so CTC feasibility is the same
  as our K3 head's. main.py only needs model.conv1d.kernel_size, so conv1d is a parameter-free stub.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import slr_network                       # CorrNet (main.py's directory is on sys.path)
import utils
from modules.tconv import TemporalConv


class LocalWeighting(nn.Module):
    """TLP's Local_Weighting: x + x * (sigmoid(IN(conv5(x))) - 0.5), conv initialised to zero."""

    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=5, stride=1, padding=2)
        self.insnorm = nn.InstanceNorm1d(channels, affine=True)
        self.conv.weight.data.fill_(0.0)

    def forward(self, x):
        return x + x * (torch.sigmoid(self.insnorm(self.conv(x))) - 0.5)


class TemporalLiftPool(nn.Module):
    """TLP's Temporal_LiftPool (kernel 2): split even/odd steps, predict odd from even (d = odd - P(even)),
    update even with the detail (s = even + U(d)); output weight1(s) + weight2(d); losses ||s - odd||_2, ||d||_2."""

    def __init__(self, channels, kernel_size=2):
        super().__init__()
        if kernel_size != 2:
            raise ValueError("only kernel_size 2 (TLP's setting) is implemented")
        self.kernel_size = kernel_size

        def branch():
            b = nn.Sequential(nn.Conv1d(channels, channels, 3, 1, 1, groups=channels), nn.ReLU(inplace=True),
                              nn.Conv1d(channels, channels, 1, 1, 0), nn.Tanh())
            b[2].weight.data.fill_(0.0)
            return b

        self.predictor, self.updater = branch(), branch()
        self.weight1, self.weight2 = LocalWeighting(channels), LocalWeighting(channels)

    def forward(self, x):
        t = x.size(2) // 2 * 2                    # deviation (1): odd length -> drop the last step, as MaxPool1d does
        xe, xo = x[:, :, 0:t:2], x[:, :, 1:t:2]
        d = xo - self.predictor(xe)
        s = xe + self.updater(d)
        return self.weight1(s) + self.weight2(d), torch.norm(s - xo, p=2), torch.norm(d, p=2)


class TLPTemporalConv(TemporalConv):
    """CorrNet's TemporalConv with every P2 max-pool replaced by a TemporalLiftPool; same update_lgt."""

    def __init__(self, input_size, hidden_size, conv_type=2, use_bn=False, num_classes=-1):
        super().__init__(input_size, hidden_size, conv_type, use_bn, num_classes)
        layers, ch = [], input_size
        for m in self.temporal_conv:
            if isinstance(m, nn.MaxPool1d):
                layers.append(TemporalLiftPool(ch, kernel_size=2))
            else:
                if isinstance(m, nn.Conv1d):
                    ch = m.out_channels
                layers.append(m)
        self.temporal_conv = nn.ModuleList(layers)

    def forward(self, frame_feat, lgt):
        x, loss_u, loss_p = frame_feat, 0.0, 0.0
        for m in self.temporal_conv:
            if isinstance(m, TemporalLiftPool):
                x, lu, lp = m(x)
                loss_u, loss_p = loss_u + lu, loss_p + lp
            else:
                x = m(x)
        lgt = self.update_lgt(lgt)
        logits = self.fc(x.transpose(1, 2)).transpose(1, 2)
        return {"visual_feat": x.permute(2, 0, 1), "conv_logits": logits.permute(2, 0, 1), "feat_len": lgt.cpu(),
                "loss_LiftPool_u": loss_u, "loss_LiftPool_p": loss_p}


class TLPSLRModel(slr_network.SLRModel):
    def __init__(self, **kw):
        if kw.get("c2d_type") != "none" or kw.get("conv_type") != 2:
            raise ValueError("TLPSLRModel is the frozen-feature TLP head: needs c2d_type none and conv_type 2")
        super().__init__(**kw)
        old = self.conv1d
        hidden = kw.get("hidden_size", 1024)
        self.conv1d = TLPTemporalConv(input_size=old.input_size, hidden_size=hidden, conv_type=2,
                                      use_bn=kw.get("use_bn", False), num_classes=self.num_classes)
        self.conv1d.fc = old.fc                    # keeps the shared / weight-normalised classifier set up by SLRModel

    @staticmethod
    def video_collate_pad(x, len_x, total_stride=4, left_pad=6):
        """CorrNet/TLP video-collate padding for (B, C, T) features: per sample, left_pad copies of the first step, the
        sequence, then copies of its last step up to ceil(T_max / 4) * 4 + 2 * left_pad; length ceil(L / 4) * 4 + 12."""
        lens = [int(l) for l in len_x]
        t_new = int(math.ceil(max(lens) / total_stride)) * total_stride + 2 * left_pad
        out = []
        for i, l in enumerate(lens):
            xi = x[i, :, :l]
            out.append(torch.cat([xi[:, :1].expand(-1, left_pad), xi, xi[:, -1:].expand(-1, t_new - l - left_pad)], 1))
        new_len = torch.LongTensor([int(math.ceil(l / total_stride)) * total_stride + 2 * left_pad for l in lens])
        return torch.stack(out), new_len.to(len_x.device)

    def forward(self, x, len_x, label=None, label_lgt=None):
        assert x.dim() == 3, "frozen features (B, C, T) only"
        x, len_x = self.video_collate_pad(x, len_x)
        c = self.conv1d(x, len_x)
        lgt = c["feat_len"]
        outputs = self.classifier(self.temporal_model(c["visual_feat"], lgt)["predictions"])
        pred = None if self.training else self.decoder.decode(outputs, lgt, batch_first=False, probs=False)
        conv_pred = None if self.training else self.decoder.decode(c["conv_logits"], lgt, batch_first=False,
                                                                   probs=False)
        return {"feat_len": lgt, "conv_logits": c["conv_logits"], "sequence_logits": outputs,
                "conv_sents": conv_pred, "recognized_sents": pred,
                "loss_LiftPool_u": c["loss_LiftPool_u"], "loss_LiftPool_p": c["loss_LiftPool_p"]}

    def criterion_calculation(self, ret_dict, label, label_lgt):
        loss = super().criterion_calculation(ret_dict, label, label_lgt)
        for k, key in (("Cu", "loss_LiftPool_u"), ("Cp", "loss_LiftPool_p")):
            if k in self.loss_weights:
                loss = loss + self.loss_weights[k] * ret_dict[key]
        return loss

    def criterion_init(self):
        super().criterion_init()
        self.loss["CTCLoss"] = torch.nn.CTCLoss(reduction="none", zero_infinity=True)   # deviation (2)
        return self.loss


class _NoConv(nn.Module):
    """Parameter-free stand-in: CorrNet/main.py reads model.conv1d.kernel_size for the dataloader."""
    kernel_size = ["K1"]


class SinusoidalPositions(nn.Module):
    def __init__(self, d_model, max_len=4096):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x):                        # (B, T, D)
        if x.size(1) > self.pe.size(0):
            raise ValueError(f"sequence of {x.size(1)} steps > {self.pe.size(0)} positions")
        return x + self.pe[: x.size(1)].unsqueeze(0)


class TransformerSLRModel(nn.Module):
    def __init__(self, num_classes, c2d_type, gloss_dict=None, loss_weights=None, feature_dim=768, d_model=512,
                 num_layers=4, nhead=8, dim_feedforward=2048, dropout=0.1, **unused):
        super().__init__()
        if c2d_type != "none":
            raise ValueError("TransformerSLRModel is a frozen-feature head: needs c2d_type none")
        if set(loss_weights or {}) != {"SeqCTC"}:
            raise ValueError(f"TransformerSLRModel uses SeqCTC only, got loss_weights {loss_weights}")
        self.num_classes, self.loss_weights, self.loss = num_classes, loss_weights, dict()
        self.criterion_init()
        self.decoder = utils.Decode(gloss_dict, num_classes, "beam")
        self.conv1d = _NoConv()
        self.input_proj = nn.Linear(feature_dim, d_model)
        self.pos = SinusoidalPositions(d_model)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, activation="relu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers, norm=nn.LayerNorm(d_model),
                                             enable_nested_tensor=False)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x, len_x, label=None, label_lgt=None):
        assert x.dim() == 3, "frozen features (B, C, T) only"
        h = self.drop(self.pos(self.input_proj(x.transpose(1, 2))))               # (B, T, D)
        lgt = len_x.cpu()
        pad = torch.arange(h.size(1))[None, :] >= lgt[:, None]                     # True = padding
        h = self.encoder(h, src_key_padding_mask=pad.to(h.device))
        outputs = self.classifier(h).transpose(0, 1)                               # (T, B, C)
        pred = None if self.training else self.decoder.decode(outputs, lgt, batch_first=False, probs=False)
        return {"feat_len": lgt, "conv_logits": None, "sequence_logits": outputs,
                "conv_sents": pred, "recognized_sents": pred}

    def criterion_calculation(self, ret_dict, label, label_lgt):
        return self.loss_weights["SeqCTC"] * self.loss["CTCLoss"](
            ret_dict["sequence_logits"].log_softmax(-1), label.cpu().int(), ret_dict["feat_len"].cpu().int(),
            label_lgt.cpu().int()).mean()

    def criterion_init(self):
        self.loss["CTCLoss"] = torch.nn.CTCLoss(reduction="none", zero_infinity=False)
        return self.loss
