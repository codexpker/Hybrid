"""Receiver-conditioned masking with an exact channel-independent encoder cache."""

import math

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .model import D, LAGS, N, P, W, MaskedDetector, evaluation_masks, mask_pair, restore_read_range


class ReceiverConditioned(MaskedDetector):
    def __init__(self):
        super().__init__("full", restore_range=True)
        self.model_type = "receiver_conditioned_range"
        self.receiver_chunk = 4

    def _cache(self, x, mask):
        patches = x.transpose(1, 2).unflatten(-1, (N, P))
        three = torch.cat((patches, patches.masked_fill(mask[..., None], 0),
                          patches.masked_fill(~mask[..., None], 0)), dim=0)
        full, first, second = self.encoder(three, output_hidden_states=False).last_hidden_state.chunk(3)
        own = torch.where(mask[..., None], first, second)
        return full, own

    def _chunk(self, full, own, raw, sample_valid, mask, start, stop, last_only):
        rr = self.read
        all_c = raw.shape[1]
        rec = torch.arange(start, stop, device=raw.device)
        same = torch.arange(all_c, device=raw.device)[None, :] == rec[:, None]
        span = slice(-1, None) if last_only else slice(None)
        full = full[:, :, span]
        own_e = own[:, start:stop, span]
        n = own_e.shape[2]
        # Only the receiver is replaced in this view's shared order context.
        # Exclude this receiver before reduction rather than adding and
        # subtracting its unmasked code, which could preserve rounding traces.
        total = full[:, None].masked_fill(same[None, :, :, None, None], 0).sum(2) + own_e
        alpha = rr.order(total / all_c).squeeze(-1).sigmoid()
        index = rr.index[span]
        inside = rr.inside[span]
        raw_segments = raw[:, :, index].permute(0, 2, 1, 3, 4)  # B,N,C,L,P
        # For each requested patch select the receiver's hidden view exactly.
        same_view = sample_valid[:, start:stop, index] != mask[:, start:stop, span, None, None]
        visible = torch.where(same[None, :, None, :, None, None],
                              same_view[:, :, :, None], True)
        visible = visible & inside[None, None, :, None, :, None]
        signal = raw_segments[:, None] * visible
        phase = -math.pi / 2 * alpha[..., None] * rr.modes
        re = torch.einsum("if,brnf,jf->brnij", rr.basis, phase.cos(), rr.basis)
        im = torch.einsum("if,brnf,jf->brnij", rr.basis, phase.sin(), rr.basis)
        zr = torch.einsum("brnclt,brnft->brnclf", signal, re)
        zi = torch.einsum("brnclt,brnft->brnclf", signal, im)
        z = torch.cat((zr.unflatten(-1, (4, 4)), zi.unflatten(-1, (4, 4))), -1)
        lag = raw.new_tensor(LAGS).div(32)[None, None, None, None, :, None]
        context = torch.cat((visible.to(raw.dtype), lag.expand(*visible.shape[:-1], 1)), -1)
        kv = []
        for layer in (rr.key, rr.value):
            # Algebraic splitting avoids broadcasting 64 sender features over
            # every lag, band, and receiver. All paths remain differentiable.
            encoded = F.linear(full, layer.weight[:, 25:])
            receiver = F.linear(own_e, layer.weight[:, 25:])
            encoded = torch.where(same[None, :, None, :, None],
                                  receiver[:, :, :, None], encoded.transpose(1, 2)[:, None])
            q = F.linear(z, layer.weight[:, :8])
            q = q + F.linear(context, layer.weight[:, 8:25], layer.bias)[..., None, :]
            q = q + encoded[..., None, None, :]
            kv.append(q.permute(0, 1, 2, 5, 3, 4, 6).flatten(-3, -2))
        key, value = kv
        key = key + rr.band[None, None, None, :, None, :]
        query = rr.query(own_e)[..., None, :] + rr.band
        allowed = visible.any(-1).flatten(-2)
        read = F.scaled_dot_product_attention(query.reshape(-1, 4, 1, 16),
                    key.reshape(-1, 4, all_c * len(LAGS), 16),
                    value.reshape(-1, 4, all_c * len(LAGS), 16),
                    attn_mask=allowed.reshape(-1, 1, 1, all_c * len(LAGS)), dropout_p=0.)
        read = read.reshape(len(raw), stop - start, n, 4, 16)
        weights = rr.band_weight(own_e).softmax(-1)
        delta = rr.output((read * weights[..., None]).flatten(-2))
        return self.head(restore_read_range(own_e, delta)).reshape(len(raw), stop - start, n, P)

    def reconstruct(self, x, mask, last_only=False):
        if self.training:
            raise ValueError("The fixed range experiments use deterministic eval-mode forward and autograd.")
        full, own = self._cache(x, mask)
        raw = x.transpose(1, 2)
        seen = mask.repeat_interleave(P, dim=-1)
        values = []
        for start in range(0, x.shape[-1], self.receiver_chunk):
            args = (full, own, raw, seen, mask, start, min(start + self.receiver_chunk, x.shape[-1]), last_only)
            if torch.is_grad_enabled():
                values.append(checkpoint(self._chunk, *args, use_reentrant=False, preserve_rng_state=False))
            else:
                values.append(self._chunk(*args))
        return torch.cat(values, dim=1)

    def forward(self, x, mask=None, details=False, loss=True, **intervention):
        if x.shape[1] != W or details or intervention:
            raise ValueError("Use the receiver-conditioned model on complete W192 views.")
        if mask is None:
            mask = mask_pair(len(x), x.shape[-1], device=x.device)
        return self.outputs(x, self.reconstruct(x, mask), loss)

    def score(self, x, **intervention):
        if intervention:
            raise ValueError("Use the fixed receiver-conditioned score.")
        last = x[:, -P:].transpose(1, 2).unsqueeze(-2)
        original = self.encoder.patch_embedding(last)
        scores = []
        for mask in evaluation_masks(x.shape[-1], x.device):
            prediction = self.reconstruct(x, mask[None].expand(len(x), -1, -1), last_only=True)
            cosine = F.cosine_similarity(original, self.encoder.patch_embedding(prediction), dim=-1, eps=1e-8)
            scores.append(((last - prediction)[..., -1].abs() + 1 - cosine).mean((1, 2)))
        return torch.stack(scores).mean(0)
