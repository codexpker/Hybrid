import torch
from torch import nn
from ..lag_masked.vendor.config import PatchDetectorConfig
from ..lag_masked.vendor.contrast import PatchMixerContrastEncoder

SCALES = (4, 8, 16, 32)
LAGS = (0, 1, 2, 4, 8, 16, 32)


def normalize(x, observed):
    assert x.shape == observed.shape and x.ndim == 3 and x.shape[-1] == 192
    valid = observed.bool() & x.isfinite()
    raw = x.masked_fill(~valid, 0)
    h = raw[..., :160]
    v = valid[..., :160]
    n = v.sum(-1, True).clamp_min(1)
    mean = h.sum(-1, True) / n
    scale = (((h - mean).square() * v).sum(-1, True) / n).sqrt().clamp_min(0.05)
    return ((raw - mean) / scale).masked_fill(~valid, 0), valid, scale


class Own(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = PatchMixerContrastEncoder(
            PatchDetectorConfig(
                window_length=192, num_channels=1, dropout=0.0, device="cpu"
            )
        )
        self.valid = nn.Linear(16, 64, bias=False)
        nn.init.zeros_(self.valid.weight)
        self.head = nn.Sequential(nn.Identity(), nn.Linear(64, 16))

    def forward(self, x, v, length):
        mask = v & (torch.arange(192, device=x.device) < 192 - length)
        z = self.encoder.patch_embedding((x * mask).unflatten(-1, (12, 16)))
        z = z + self.valid(mask.float().unflatten(-1, (12, 16)))
        h, _ = self.encoder.mlp_mixer_encoder(z, output_hidden_states=False)
        return self.head(h).flatten(-2)[..., -length:], h.mean(-2)
