"""Continuous normal operating state and a receiver-level composite conditional density."""

import hashlib
import json
import sys
import time
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .receiver_model import ReceiverModel
from .reference_model import initialize
from .revision_tail import groups
from .train import batches, write, digest

OUT = Path("results/receiver_operating_state")
# Fixed seeded source-FIT plans and paired source SELECT cadence.
SEEDS = (2025, 2026, 2027)
ARMS = ("adaptive", "time", "fourier", "interval")


class OperatingState(ReceiverModel):
    def __init__(self, arm):
        super().__init__(arm if arm in ("time", "fourier") else "endpoint")
        # Reuse the historical patch encoder and actual receiver sender selection.
        del self.context, self.mean_map, self.noise
        self.fixed_interval = arm == "interval"
        self.role = nn.Sequential(nn.Linear(50, 16), nn.Tanh())
        self.scene = nn.Sequential(
            nn.Linear(16, 8), nn.Tanh(), nn.Linear(8, 4), nn.Tanh()
        )
        self.level = nn.Linear(16, 5)
        self.lag_loading = nn.Linear(16, 16)
        self.response = nn.Linear(16, 1)
        self.variance_head = nn.Linear(16, 1)
        self.state_update = nn.Parameter(torch.zeros(4, 5))
        self.response_update = nn.Parameter(torch.zeros(16))

    def components(self, x):
        hist = x[:, :64].transpose(1, 2)
        m = hist.mean(-1, True)
        enc, s, re, im, order = self.encoded(hist)
        role = self.role(torch.cat((enc, m.asinh(), s.log()), -1))
        scene = self.scene(role.mean(1))
        values, desc, _, available = self.candidates(x, hist, m, s)
        dyn, spec = self.decode(enc).chunk(2, -1)
        dyn = s * (dyn - dyn.mean(-1, True))
        v = torch.stack(values, -2) * s[..., None]
        v = v - v.mean(-1, True)
        bias = self.edge(torch.stack(desc, -2)).squeeze(-1)
        # If a path is unavailable, its centered value vanishes, and it gets no mass.
        mask = torch.stack(available, -2).any(-1)
        loading = self.lag_loading(role).unflatten(-1, (4, 4))
        lv = self.level(role)
        if self.fixed_interval:
            bounds = self.bounds[
                torch.bucketize(s[..., 0].log().contiguous(), self.cuts)
            ]
            last = hist[..., -1:].clamp(bounds[..., :1], bounds[..., 1:])
            lv = torch.cat((last, torch.zeros_like(lv[..., 1:])), dim=-1)
        spectral = (3 * (spec / 3).tanh()).exp()
        p = sum(
            torch.einsum("bki,bck,bkj->bcij", mat, spectral, mat) for mat in (re, im)
        )
        logv = 2 * s[..., 0].log() + 6 * (self.variance_head(role)[..., 0] / 6).tanh()
        physical = p * (-logv).exp()[..., None, None]
        return (
            (scene, role, lv, loading, bias, mask, self.response(role)[..., 0]),
            dyn,
            v,
            physical,
            order,
        )

    def coefficients(self, features, sw=None, rw=None):
        scene, role, lv, loading, bias, mask, gain = features
        sw = self.state_update if sw is None else sw
        rw = self.response_update if rw is None else rw
        augmented = torch.cat((scene, torch.ones_like(scene[..., :1])), dim=-1)
        state = scene + (augmented @ sw.mT).tanh()
        level = lv[..., 0] + (lv[..., 1:] * state[:, None]).sum(-1)
        logits = bias + (loading * state[:, None, None]).sum(-1)
        alpha = logits.masked_fill(~mask, -1e4).softmax(-1) * mask
        gain = 2 * (gain + (role * rw).sum(-1)).tanh()
        return torch.cat((level[..., None], gain[..., None] * alpha), -1)

    def distribution_block(self, x):
        features, dyn, v, p, order = self.components(x)
        coeff = self.coefficients(features)
        mu = dyn + coeff[..., :1] + (v * coeff[..., 1:, None]).sum(-2)
        return mu, p, order, features, coeff

    def forward(self, x):
        mu, p, *_ = self.distribution_block(x)
        r = x[:, 64:].transpose(1, 2) - mu
        q = (r[..., None, :] @ p @ r[..., None])[..., 0, 0]
        return ((q - torch.linalg.slogdet(p).logabsdet) / 16).mean()


RESPONSE_OUT = Path("results/receiver_response")
RESPONSE_ARMS = (
    "response_adaptive",
    "response_time",
    "response_fourier",
    "response_rolling",
)


COHERENT_OUT = Path("results/receiver_coherent")
COHERENT_ARMS = (
    "coherent_full",
    "coherent_origin",
    "coherent_role_prec",
    "coherent_forced",
    "coherent_time_repr",
    "coherent_time_prec",
)


def output_root(arm):
    if arm.startswith("envelope_"):
        return Path("results/receiver_response_gap")
    if arm.startswith("increment_"):
        return Path("results/receiver_increment")
    if arm in COHERENT_ARMS:
        return COHERENT_OUT
    return RESPONSE_OUT if arm in RESPONSE_ARMS else OUT


def fresh(arm, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if arm.startswith("increment_"):
            from .increment_model import IncrementReceiver

            m = IncrementReceiver(arm).cuda()
        elif arm in COHERENT_ARMS:
            from .coherent_state import CoherentState

            m = CoherentState(arm).cuda()
        elif arm in RESPONSE_ARMS:
            from .response_state import ResponseState

            m = ResponseState(arm).cuda()
        else:
            m = OperatingState(arm).cuda()
    initialize(m, groups("source")["fit"])
    return m


@lru_cache(16)
def parent(arm, seed, init="source"):
    if arm.startswith("envelope_"):
        from .response_envelope import load_parent

        return load_parent(arm, seed, init)
    path = output_root(arm) / "models" / f"{arm}_{seed}"
    m = fresh(arm, seed)
    if init == "random":
        sha = hashlib.sha256(
            b"".join(
                t.detach().cpu().numpy().tobytes() for t in m.state_dict().values()
            )
        ).hexdigest()
    else:
        sha = digest(path / "selected.pt")
        assert json.loads((path / "receipt.json").read_text())["sha256"] == sha
        m.load_state_dict(torch.load(path / "selected.pt", weights_only=True))
    return m.eval(), sha


def fit(arm, seed):
    path = output_root(arm) / "models" / f"{arm}_{seed}"
    path.mkdir(parents=True, exist_ok=True)
    if (path / "receipt.json").exists():
        return
    t = time.monotonic()
    m = fresh(arm, seed)
    # Target-only residual corrections start at zero, outside source optimization.
    m.state_update.requires_grad_(False)
    m.response_update.requires_grad_(False)
    opt = torch.optim.AdamW(
        [v for v in m.parameters() if v.requires_grad], lr=0.001, weight_decay=0.0001
    )
    data = groups("source")
    valid = list(batches(data["select"], np.random.default_rng(88201), 64))
    x = valid[0][:3]
    y = x.clone()
    y[:, 64:, 1] += 77
    with torch.no_grad():
        out = m.distribution_block(x)
        other = m.distribution_block(y)
        isolation = max(
            float((out[i][:, 1] - other[i][:, 1]).abs().max()) for i in (0, 1, 4)
        )
        assert isolation == 0 and torch.equal(out[2], other[2])
    if arm in (*RESPONSE_ARMS, *COHERENT_ARMS):
        shifted = x.clone()
        shifted[:, :64, 1] += 2.0
        with torch.no_grad():
            f = m.components(x)[0]
            s = m.components(shifted)[0]
            # Exact diagonal exclusion precedes all inter-variable averaging.
            torch.testing.assert_close(f[0][:, 1], s[0][:, 1], rtol=0, atol=0)
            if arm != "response_rolling":
                torch.testing.assert_close(f[2][:, 1], s[2][:, 1], rtol=1e-4, atol=1e-4)
        inp = x.clone().requires_grad_()
        pred = m.distribution_block(inp)[0].mean(-1)
        peer_level_gradient = max(
            float(
                torch.autograd.grad(pred[:, j].sum(), inp, retain_graph=True)[0][:, 64:]
                .abs()
                .max()
            )
            for j in range(min(8, pred.shape[1]))
        )
        assert peer_level_gradient > 0
    m(x).backward()
    grads = {
        key: sum(float(p.grad.norm()) for p in mod.parameters() if p.grad is not None)
        for key, mod in [
            ("scene", m.scene),
            ("role", m.role),
            ("level", m.level),
            ("lag_loadings", m.lag_loading),
            ("coordinate_order", m.order),
        ]
    }
    assert (
        grads["scene"] > 0
        and grads["lag_loadings"] > 0
        and (
            arm not in ("adaptive", "interval", "response_adaptive", "response_rolling")
            or grads["coordinate_order"] > 0
        )
    )
    assert arm == "interval" or grads["level"] > 0
    fingerprint = hashlib.sha256()
    rng = np.random.default_rng(seed)
    best = float("inf")
    at = 0
    curve = []
    incremental = arm.startswith("increment_")
    if incremental:
        first = [[r[: len(r) // 2] for r in records] for records in data["fit"]]
        second = [[r[len(r) // 2 :] for r in records] for records in data["fit"]]
        assert all(
            len(r) >= 72 for half in (first, second) for dom in half for r in dom
        )
        risk_parameters = [
            p
            for layer in (m.edge, m.null, m.risk_read, m.lag_loading)
            for p in layer.parameters()
        ]
    for i in range(1921):
        if i % 80 == 0:
            with torch.no_grad():
                loss = float(np.mean([m(w).item() for w in valid]))
            assert np.isfinite(loss)
            curve.append([i, loss])
            if loss < best:
                at = i
                best = loss
                torch.save(m.state_dict(), path / "selected.pt")
            if i >= 480 and i - at >= 400:
                break
        if i == 1920:
            break
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = 0.001 * min((i + 1) / 48, 1)
        if incremental:
            for w in batches(first, rng, 8, fingerprint):
                (m.source_loss(w, False) / 2).backward()
            for w in batches(second, rng, 8, fingerprint):
                (m.source_loss(w, True) / 2).backward(inputs=risk_parameters)
        else:
            for w in batches(data["fit"], rng, 16, fingerprint):
                (m(w) / 2).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 3, error_if_nonfinite=True)
        opt.step()
    write(
        path / "receipt.json",
        dict(
            arm=arm,
            seed=seed,
            steps=i,
            selected=at,
            curve=curve,
            plan=fingerprint.hexdigest(),
            sha256=digest(path / "selected.pt"),
            seconds=time.monotonic() - t,
            hidden_truth_error=isolation,
            gradients=grads,
        ),
    )
    print(arm, seed, at, i, flush=True)


if __name__ == "__main__":
    for arm in sys.argv[1:]:
        for seed in SEEDS:
            fit(arm, seed)
