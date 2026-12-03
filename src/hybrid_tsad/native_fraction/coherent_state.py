"""One receiver-excluded operating state for the sender and receiver levels."""

import torch
from torch import nn
from .response_state import ResponseState

# Fixed input fields, followed in cache by Q at Z, cross and Gram under P_base.
WIDTHS = (4, 16, 5, 16, 4, 4, 1, 16, 8, 1)


def mapping(f, sw, rw):
    scene, role, lv, load, bias, mask, gain, sender_load, var_terms, null_bias = f
    z = scene + (scene @ sw[:, :4].mT + sw[:, 4]).tanh()
    level = lv[..., 0] + (lv[..., 1:] * z).sum(-1)
    logits = (bias + (load * z[..., None, :]).sum(-1)).masked_fill(~mask.bool(), -1e4)
    alpha = torch.cat((logits, null_bias), -1).softmax(-1)[..., :4] * mask
    gain = 2 * (gain.squeeze(-1) + role @ rw).tanh()
    weights = alpha * gain[..., None]
    sender_adjust = (sender_load * z[..., None, :]).sum(-1)
    intercept = level - (weights * sender_adjust).sum(-1)
    coef = torch.cat((intercept[..., None], weights), -1)
    # A source-learned correction in log variance, evaluated at the live relation use.
    u = (
        alpha * (var_terms[..., 0] + gain[..., None].square() * var_terms[..., 1])
    ).sum(-1)
    logvar = 3 * (u / 3).tanh()
    return coef, logvar, level, alpha, gain


class CoherentState(ResponseState):
    def __init__(self, arm):
        super().__init__("response_adaptive")
        self.version = arm
        self.time_tokens = arm == "coherent_time_repr"
        self.time_precision = arm == "coherent_time_prec"
        self.null = nn.Linear(16, 1)
        self.relation_variance = nn.Sequential(
            nn.Linear(5, 12), nn.Tanh(), nn.Linear(12, 2)
        )
        nn.init.zeros_(self.relation_variance[-1].bias)

    def components(self, x, *, return_edges=False):
        f, d, _, base, order, edges = super().components(x, diagnostics=True)
        scene, role, lv, load, bias, mask, gain = f
        dirs = []
        sender_load = []
        cond = []
        eligible = []
        for l, (ix, cur, slope, risk, var, leverage, _) in enumerate(edges):
            usable = mask[..., l : l + 1]
            if self.version != "coherent_forced":
                usable = usable & (risk < var)
            # Reliability uses held-out HISTORY only, so it remains fixed under
            # hypothetical substitution of the sender's level at aligned positions.
            k = usable * slope / (1 + risk * (1 + leverage))
            origin = lv[..., 0].gather(1, ix[..., 0])[..., None]
            loading = lv[..., 1:].gather(1, ix.expand(-1, -1, 4))
            dirs.append(k * (cur - origin))
            sender_load.append(k * loading)
            cond.append(
                torch.cat(
                    (
                        risk.log1p(),
                        var.log1p(),
                        leverage.log1p(),
                        k.asinh(),
                        torch.full_like(k, l / 3),
                    ),
                    -1,
                )
            )
            eligible.append(usable[..., 0])
        sender_load = torch.stack(sender_load, -2)
        if self.version == "coherent_origin":
            sender_load = torch.zeros_like(sender_load)
        terms = self.relation_variance(torch.stack(cond, -2))
        if self.version == "coherent_role_prec":
            terms = terms * 0
        null = self.null(role)
        if self.version == "coherent_forced":
            null = null * 0 - 1e4
        result = (
            (
                scene,
                role,
                lv,
                load,
                bias,
                torch.stack(eligible, -1),
                gain[..., None],
                sender_load,
                terms,
                null,
            ),
            d,
            torch.stack(dirs, -2),
            base,
            order,
        )

        return (*result, edges) if return_edges else result

    def coefficients(self, f, sw=None, rw=None):
        return mapping(
            f,
            self.state_update if sw is None else sw,
            self.response_update if rw is None else rw,
        )[0]

    def distribution_block(self, x):
        f, d, v, base, order = self.components(x)
        c, logv, _, _, _ = mapping(f, self.state_update, self.response_update)
        mu = d + c[..., :1] + (c[..., 1:, None] * v).sum(-2)
        return mu, base * (-logv).exp()[..., None, None], order, f, c

    def physical(self, x, w=None, *, diagnostics=False):
        f, d, v, base, order = self.components(x)
        sw, rw = (
            (self.state_update, self.response_update)
            if w is None
            else (w[:20].reshape(4, 5), w[20:])
        )
        c, logv, level, alpha, gain = mapping(f, sw, rw)
        mu = d + c[..., :1] + (c[..., 1:, None] * v).sum(-2)
        p = base * (-logv).exp()[..., None, None]
        if diagnostics:
            z = f[0] + (f[0] @ sw[:, :4].mT + sw[:, 4]).tanh()
            # Scope is the full version: evaluate the algebraic level substitution
            # with frozen relation coefficients, recomputing the sender basis.
            vnorm = (f[7] * z[..., None, :]).sum(-1)[..., None].expand_as(v)
            gap = c[..., :1] + (c[..., 1:, None] * vnorm).sum(-2) - level[..., None]
            return mu, p, f[2][..., 0], level, d, mu - d - level[..., None], gap
        return mu, p, level, alpha, gain
