"""Constrain operating-state peer forecasts to normal-source response support."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from .increment_model import IncrementReceiver
from .revision_tail import groups
from .train import batches, digest, write

OUT = Path("results/receiver_response_gap")
PARENTS = {
    "envelope_full": "increment_full",
    "envelope_uncapped": "increment_full",
    "envelope_time_repr": "increment_time_repr",
    "envelope_time_prec": "increment_time_prec",
}
ARMS = tuple(PARENTS)


def multiplier(energy, radius):
    return (radius / energy.clamp_min(1.0e-12)).clamp(max=1).sqrt()


class EnvelopeReceiver(IncrementReceiver):
    def __init__(self, arm):
        super().__init__(PARENTS[arm])
        self.envelope_arm = arm
        self.register_buffer("radius_sq", torch.tensor(1.0))
        self.register_buffer("dispersion", torch.tensor(1.0))

    def parts(self, x, w=None):
        mu, b, p, h, o, f, c, a, g, d, v = super().parts(x, w)
        delta = mu - b
        energy = (delta[..., None, :] @ p @ delta[..., None])[..., 0, 0] * (-h).exp()
        scale = multiplier(energy, self.radius_sq)
        mu = b + scale[..., None] * delta
        own = torch.cat(((b - d)[..., :1], torch.zeros_like(c[..., 1:])), dim=-1)
        return (
            mu,
            b,
            p,
            h + self.dispersion.log(),
            o,
            f,
            own + scale[..., None] * (c - own),
            a,
            g,
            d,
            v,
        )


@torch.no_grad()
def fit(arm, seed, init):
    from .operating_state import parent

    tic = time.monotonic()
    path = OUT / "models" / f"{arm}_{seed}"
    tag = "receipt.json" if init == "source" else "random.json"
    if (path / tag).exists():
        return
    path.mkdir(parents=True, exist_ok=True)
    prior, sha = parent(PARENTS[arm], seed, init)
    model = EnvelopeReceiver(arm).cuda().eval()
    keys = model.load_state_dict(prior.state_dict(), strict=False)
    assert (
        set(keys.missing_keys) == {"radius_sq", "dispersion"}
        and not keys.unexpected_keys
    )
    rng = np.random.default_rng(190713)
    raw = groups("source")
    quarters = [
        [
            [a[i * len(a) // 4 : (i + 1) * len(a) // 4] for a in domain]
            for domain in raw["fit"]
        ]
        for i in range(4)
    ]
    assert min(len(a) for quarter in quarters for dom in quarter for a in dom) >= 72

    def sample(ids, energy):
        out = [[], []]
        for t in range(64):
            for di, x in enumerate(batches(quarters[ids[t % 2]], rng, 16)):
                if energy:
                    mu, b, p, h, *_ = prior.parts(x)
                    r = mu - b
                else:
                    mu, b, p, h, *_ = model.parts(x)
                    r = x[:, 64:].mT - mu
                q = (r[..., None, :] @ p @ r[..., None])[..., 0, 0] * (-h).exp()
                ix = torch.as_tensor(
                    rng.integers(x.shape[-1], size=(len(x), 32)), device=x.device
                )
                out[di].append(q.gather(1, ix).flatten().cpu())
        return [torch.cat(v) for v in out]

    en = sample((0, 2), True)
    # Equal domain mass conditional on nonzero proposals in each source.
    act = [v[v > 1.0e-12].numpy() for v in en]
    combined = np.concatenate(act)
    weights = np.concatenate([np.full(len(v), 0.5 / len(v)) for v in act])
    ix = np.argsort(combined)
    radius = float(combined[ix[np.searchsorted(np.cumsum(weights[ix]), 0.95)]])
    model.radius_sq.fill_(1.0e30 if arm == "envelope_uncapped" else radius)
    q = sample((1, 3), False)
    model.dispersion.fill_(max(1.0e-6, float(torch.cat(q).mean() / 8)))
    val = [
        float(model(x))
        for x in batches(raw["select"], np.random.default_rng(88201), 64)
    ]
    file = path / ("selected.pt" if init == "source" else "random.pt")
    torch.save(model.state_dict(), file)
    write(
        path / tag,
        dict(
            arm=arm,
            seed=seed,
            init=init,
            parent=sha,
            sha256=digest(file),
            source_support_quantile=radius,
            radius_sq=float(model.radius_sq),
            dispersion=float(model.dispersion),
            normal_select_nll=val,
            active_counts=[len(v) for v in act],
            seconds=time.monotonic() - tic,
        ),
    )
    print(arm, seed, init, flush=True)


def load_parent(arm, seed, init):
    path = OUT / "models" / f"{arm}_{seed}"
    file = path / ("selected.pt" if init == "source" else "random.pt")
    receipt = json.loads(
        (path / ("receipt.json" if init == "source" else "random.json")).read_text()
    )
    model = EnvelopeReceiver(arm).cuda()
    assert digest(file) == receipt["sha256"]
    model.load_state_dict(torch.load(file, weights_only=True))
    return model.eval(), receipt["sha256"]


if __name__ == "__main__":
    import sys

    for arm in sys.argv[1:]:
        for seed in (2025, 2026, 2027):
            fit(arm, seed, "source")
            if arm == "envelope_full":
                fit(arm, seed, "random")
