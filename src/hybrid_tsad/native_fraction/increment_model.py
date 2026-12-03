"""Receiver-query normal innovation experts with full-block predictive risk supervision."""

import torch
from torch import nn
from torch.nn import functional as F
from .coherent_state import CoherentState
from .receiver_model import LAGS

ARMS = (
    "increment_full",
    "increment_uniform",
    "increment_joint",
    "increment_time_repr",
    "increment_time_prec",
)


def unpack(f, w):
    (
        scene,
        role,
        lv,
        load,
        bias,
        mask,
        gain,
        sender_load,
        var_terms,
        null,
        embedding,
        expert,
    ) = f
    state_w = w[:20].reshape(4, 5)
    state = scene + (scene @ state_w[:, :4].T + state_w[:, 4]).tanh()
    level = lv[..., 0] + (lv[..., 1:] * state).sum(-1)
    risk = bias + (load * state[..., None, :]).sum(-1) + embedding @ w[36:40]
    logits = risk.masked_fill(~mask.bool(), -1e4)
    alpha = torch.cat((logits, null), -1).softmax(-1)[..., :4] * mask
    gain = (
        2 * (gain + (role @ w[20:36])[..., None] + expert + embedding @ w[40:44]).tanh()
    )
    weights = alpha * gain
    shift = (sender_load * state[..., None, :]).sum(-1)
    coef = torch.cat(((level - (weights * shift).sum(-1))[..., None], weights), -1)
    logvar = (
        3
        * (
            (alpha * (var_terms[..., 0] + gain.square() * var_terms[..., 1])).sum(-1)
            / 3
        ).tanh()
    )
    return coef, logvar, level, alpha, gain


class IncrementReceiver(CoherentState):
    def __init__(self, arm):
        super().__init__("coherent_full")
        self.version = arm
        self.time_tokens = arm == "increment_time_repr"
        self.time_precision = arm == "increment_time_prec"
        self.scene_query = nn.Linear(16, 8, bias=False)
        self.scene_key = nn.Linear(16, 8, bias=False)
        self.receiver_query = nn.Linear(16, 4)
        self.sender_key = nn.Linear(16 + 16 + 5, 4)
        self.risk_read = nn.Linear(4, 1)
        self.innovation_read = nn.Linear(4, 1)
        self.register_buffer("target_extra", torch.zeros(8))

    def vector(self):
        return torch.cat(
            (self.state_update.flatten(), self.response_update, self.target_extra)
        )

    def pool_peers(self, role, peer, mask):
        if self.version == "increment_uniform":
            return super().pool_peers(role, peer, mask)
        excluded = super().pool_peers(role, peer, mask)
        logits = self.scene_query(excluded) @ self.scene_key(peer).mT / 8**0.5
        return (logits.masked_fill(~mask, -1e4).softmax(-1) * mask) @ peer

    def components(self, x):
        f, d, v, p, order, edges = super().components(x, return_edges=True)
        role = f[1]
        query = self.receiver_query(role)
        if self.version == "increment_uniform":
            query = torch.zeros_like(query)
        re, im = self.transform(order.reshape(-1))
        embeddings = []
        for l, (ix, _, k, risk, var, leverage, _) in enumerate(edges):
            sender_role = role.gather(1, ix.expand(-1, -1, role.shape[-1]))
            # Historical sender patch ending at index 63-lag, transformed in
            # the receiver's coordinate system after time-domain alignment.
            past = x[:, 56 - LAGS[l] : 64 - LAGS[l]].mT.gather(1, ix.expand(-1, -1, 8))
            normalized = (past - past.mean(-1, True)) / (
                0.01 + past.var(-1, False, True)
            ).sqrt()
            t = normalized.reshape(-1, 8, 1)
            tokens = (
                torch.cat((t, torch.zeros_like(t)), 1)
                if self.time_tokens
                else torch.cat((re @ t, im @ t), 1)
            ).reshape(*role.shape[:2], 16)
            meta = torch.cat(
                (
                    risk.log1p(),
                    var.log1p(),
                    leverage.log1p(),
                    k.asinh(),
                    torch.full_like(k, LAGS[l] / 16),
                ),
                -1,
            )
            key = self.sender_key(torch.cat((sender_role, tokens, meta), -1))
            embeddings.append((key + query + key * query).tanh())
        emb = torch.stack(embeddings, -2)
        features = list(f)
        features[4] = features[4] + self.risk_read(emb).squeeze(-1)
        return (*features, emb, self.innovation_read(emb).squeeze(-1)), d, v, p, order

    def coefficients(self, f):
        return unpack(f, self.vector())[0]

    def parts(self, x, w=None):
        f, d, v, base, order = self.components(x)
        if w is None:
            w = self.vector()
        coef, logv, level, alpha, gain = unpack(f, w)
        b = level[..., None] + d
        mu = d + coef[..., :1] + (coef[..., 1:, None] * v).sum(-2)
        return mu, b, base, logv, order, f, coef, alpha, gain, d, v

    def distribution_block(self, x):
        mu, _, base, logv, order, f, coef, *_ = self.parts(x)
        return mu, base * (-logv).exp()[..., None, None], order, f, coef

    def physical(self, x, w=None, *, diagnostics=False):
        mu, b, base, logv, _, f, coef, a, g, d, _ = self.parts(x, w)
        p = base * (-logv).exp()[..., None, None]
        level = (b - d)[..., 0]
        if diagnostics:
            sw = (self.vector() if w is None else w)[:20].reshape(4, 5)
            state = f[0] + (f[0] @ sw[:, :4].mT + sw[:, 4]).tanh()
            normal_basis = (f[7] * state[..., None, :]).sum(-1)
            excess = coef[..., 0] + (coef[..., 1:] * normal_basis).sum(-1) - level
            return (
                mu,
                p,
                f[2][..., 0],
                level,
                d,
                mu - b,
                excess[..., None].expand_as(mu),
            )
        return mu, p, level, a, g

    def source_loss(self, x, teacher):
        mu, b, p, lv, _, f, _, alpha, g, d, v = self.parts(x)
        y = x[:, 64:].mT
        r = y - mu
        q = (r[..., None, :] @ p @ r[..., None])[..., 0, 0] * (-lv).exp()
        nll = ((q - torch.linalg.slogdet(p).logabsdet + 8 * lv) / 16).mean()
        if self.version == "increment_joint":
            return nll
        # All eligible experts target the residual after the full own forecast.
        # Uniform training exposure here places no floor on deployment weights.
        shift = (f[7] * f[0][..., None, :]).sum(-1)
        inc = g[..., None] * (v - shift[..., None])
        valid = f[5].to(y.dtype)
        var = x[:, :64].var(1, correction=0) + 0.01
        residual = (y - b).detach()
        if not teacher:
            expert = (residual[..., None, :] - inc).square().mean(-1) / var[..., None]
            return nll + 0.25 * (valid * expert.log1p()).sum() / valid.sum().clamp_min(
                1
            )
        own = residual.square().mean(-1)
        alt = (residual[..., None, :] - inc.detach()).square().mean(-1)
        target = (
            (own[..., None] + 0.01 * var[..., None]) / (alt + 0.01 * var[..., None])
        ).log()
        risk = f[4] + (f[3] * f[0][..., None, :]).sum(-1) - f[9]
        return (
            F.smooth_l1_loss(risk, target.detach(), reduction="none") * valid
        ).sum() / valid.sum().clamp_min(1)
