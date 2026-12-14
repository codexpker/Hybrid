"""Scoring only. The decoder is patchwise after the encoder; omit ten unused outputs."""

import math
import torch
from torch.nn import functional as F
from .innovation_model import PeerRead


class Suffix(PeerRead):
    def forward(self, hidden, visible, valid, **kw):
        assert (
            not kw.get("details") and not torch.is_grad_enabled() and not self.training
        )
        h = hidden[:, :, -2:]
        b, c = h.shape[:2]
        idx = self.index[-2:]
        alpha = self.order(h.mean(1)).squeeze(-1).sigmoid()
        if self.arm == "alpha0":
            alpha = torch.zeros_like(alpha)
        phase = -math.pi / 2 * alpha[..., None] * self.modes
        ok = valid[:, :, idx] & self.inside[None, None, -2:, :, None]
        raw = visible[:, :, idx] * ok

        def transform(z):
            kernel = torch.einsum("if,bnf,jf->bnij", self.basis, z, self.basis)
            return torch.einsum("bcnlt,bnft->bcnlf", raw, kernel).unflatten(-1, (4, 4))

        coef = torch.cat((transform(phase.cos()), transform(phase.sin())), -1).permute(
            0, 2, 4, 1, 3, 5
        )
        enc = h.permute(0, 2, 1, 3)[:, :, None, :, None, :].expand(-1, -1, 4, -1, 7, -1)
        bits = ok.permute(0, 2, 1, 3, 4)[:, :, None].expand(-1, -1, 4, -1, -1, -1)
        lag = (
            (idx[-1, 0, 0] - idx[-1, :, 0])
            .float()
            .div(32)[None, None, None, None, :, None]
            .expand(b, 2, 4, c, -1, -1)
        )
        token = torch.cat((coef, bits.float(), lag, enc), -1).flatten(3, 4)
        k = self.key(token) + self.band[None, None, :, None, :]
        v = self.value(token)
        q = (
            self.query(h).permute(0, 2, 1, 3)[:, :, None]
            + self.band[None, None, :, None, :]
        )
        legal = ok.any(-1).permute(0, 2, 1, 3).flatten(-2)
        ids = torch.arange(c, device=h.device)
        allowed = legal[:, :, None, None, :] & (
            ids[:, None] != ids.repeat_interleave(7)[None, :]
        )
        bias = self.guide_bias(visible, valid)[:, None, None]
        a = F.scaled_dot_product_attention(
            q, k, v, attn_mask=bias.masked_fill(~allowed, -torch.inf), dropout_p=0.0
        )
        weights = self.band_weight(h).softmax(-1).permute(0, 2, 3, 1)
        read = (a * weights[..., None]).permute(0, 3, 1, 2, 4).flatten(-2)
        return F.pad(self.output(read), (0, 0, 10, 0))
