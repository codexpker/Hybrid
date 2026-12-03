"""Normal peer responses relative to a source-learned, level-shift-invariant reference."""

import torch
from torch import nn
from .operating_state import OperatingState
from .receiver_model import LAGS


class ResponseState(OperatingState):
    def __init__(self, arm):
        super().__init__(arm.removeprefix("response_"))
        self.rolling = arm == "response_rolling"
        self.peer_context = nn.Sequential(nn.Linear(18, 16), nn.Tanh())
        # Regress normal responses initially in the physical units of the sender fit.
        nn.init.zeros_(self.response.weight)
        nn.init.constant_(self.response.bias, 0.5493061443340549)

    def pool_peers(self, role, peer, mask):
        return mask.to(peer.dtype) @ peer / max(1, peer.size(1) - 1)

    def components(self, x, *, diagnostics=False):
        h = x[:, :64].mT
        b, c, _ = h.shape
        centered = h - h.mean(-1, True)
        # The encoder runs on ONE channel per independent batch element. It cannot mix
        # the held-out receiver into a sender descriptor or into another variable's order.
        enc, s, re, im, order = self.encoded(centered.reshape(b * c, 1, 64))
        enc = enc.reshape(b, c, -1)
        s = s.reshape(b, c, 1)
        role = self.role(
            torch.cat((enc, centered[..., -8:].mean(-1, True).asinh(), s.log()), -1)
        )
        peer = self.peer_context(
            torch.cat((role, h.mean(-1, True).asinh(), s.log()), -1)
        )
        offdiag = ~torch.eye(c, dtype=torch.bool, device=x.device)
        peers = self.pool_peers(role, peer, offdiag)
        scene = self.scene(peers)
        lv = self.level(role)
        # The same origin is used on both ends of an edge. Its source-learned map
        # only sees centered dynamics. In the control, both origins instead roll.
        origin = h[..., 16:48].mean(-1, True) if self.rolling else lv[..., :1]
        lv = torch.cat((origin, lv[..., 1:]), -1)
        y = h[..., 16:48]
        yc = y - y.mean(-1, True)
        sy = (yc.square().mean(-1, True) + 1e-6).sqrt()
        positions = torch.arange(64, 72, device=x.device)
        values, descriptors, masks = [], [], []
        relationships = []
        for lag in LAGS:
            a = h[..., 16 - lag : 48 - lag]
            ac = a - a.mean(-1, True)
            sx = (ac.square().mean(-1, True) + 1e-6).sqrt()
            corr = (yc @ ac.mT / 32) / (sy * sx.mT)
            strength = corr.abs().masked_fill(~offdiag, -2)
            ix = strength.argmax(-1, True)
            valid = (
                strength.topk(2).values.diff().abs() > 1e-6
                if c > 1
                else torch.zeros_like(ix, dtype=torch.bool)
            )
            rho = corr.gather(-1, ix)
            sd = sx.gather(1, ix)
            slope = rho * sy / sd
            observed = (
                x.mT if c > 1 else torch.cat((h, h[..., -1:].expand(-1, -1, 8)), -1)
            )
            sender = observed.gather(1, ix.expand(-1, -1, 72))
            check = sender[..., 48 - lag : 64 - lag]
            v = h[..., 48:64]
            risk = (
                (v - v.mean(-1, True)) - slope * (check - check.mean(-1, True))
            ).square().mean(-1, True) / s.square()
            current = sender.index_select(-1, positions - lag)
            leverage = (
                1 / 32 + ((current - a.mean(-1, True).gather(1, ix)) / sd).square() / 32
            )
            reliability = valid / (1 + risk * (1 + leverage))
            if diagnostics:
                # Current values are used in the prediction; reliability information here is strictly historical.
                baseline_risk = (v - v.mean(-1, True)).square().mean(
                    -1, True
                ) / s.square()
                past_leverage = (
                    1
                    + ((check - a.mean(-1, True).gather(1, ix)) / sd)
                    .square()
                    .mean(-1, True)
                ) / 32
                relationships.append(
                    (
                        ix,
                        current,
                        slope,
                        risk,
                        baseline_risk,
                        past_leverage,
                        reliability,
                    )
                )
            values.append(reliability * slope * (current - origin.gather(1, ix)))
            descriptors.append(
                torch.cat(
                    (
                        rho.abs(),
                        risk.log1p(),
                        (sy / s).log().clamp(-8, 8),
                        sd.log().clamp(-8, 8),
                        torch.full_like(rho, lag / 16),
                        torch.ones_like(rho),
                    ),
                    -1,
                )
            )
            masks.append(valid[..., 0])
        values = torch.stack(values, -2)
        bias = self.edge(torch.stack(descriptors, -2)).squeeze(-1)
        dyn, spec = self.decode(enc).chunk(2, -1)
        dyn = s * (dyn - dyn.mean(-1, True))
        spectral = (3 * (spec / 3).tanh()).exp()
        p = (
            torch.diag_embed(spectral)
            if getattr(self, "time_precision", False)
            else sum(
                mat.mT @ (spectral[..., None] * mat)
                for mat in (re.reshape(b, c, 8, 8), im.reshape(b, c, 8, 8))
            )
        )
        logv = 2 * s[..., 0].log() + 6 * (self.variance_head(role)[..., 0] / 6).tanh()
        p = p * (-logv).exp()[..., None, None]
        result = (
            (
                scene,
                role,
                lv,
                self.lag_loading(role).unflatten(-1, (4, 4)),
                bias,
                torch.stack(masks, -1),
                self.response(role)[..., 0],
            ),
            dyn,
            values,
            p,
            order.reshape(b, c),
        )

        return (*result, relationships) if diagnostics else result

    def coefficients(self, features, sw=None, rw=None):
        scene, role, lv, load, bias, mask, gain = features
        sw = self.state_update if sw is None else sw
        rw = self.response_update if rw is None else rw
        state = scene + (scene @ sw[:, :4].mT + sw[:, 4]).tanh()
        level = lv[..., 0] + (lv[..., 1:] * state).sum(-1)
        alpha = (bias + (load * state[..., None, :]).sum(-1)).masked_fill(
            ~mask, -1e4
        ).softmax(-1) * mask
        return torch.cat(
            (level[..., None], 2 * (gain + role @ rw).tanh()[..., None] * alpha), -1
        )
