"""Per-receiver conditional forecasts. The current sender gather precedes all current-value transforms."""

import hashlib
import json
import sys
import time
from pathlib import Path
from functools import lru_cache
import torch
from torch import nn
import numpy as np
from .model import FractionalDensity
from .reference_model import initialize
from .train import batches, digest, write
from .revision_tail import groups

OUT = Path("results/receiver_conditional_v1")
LAGS = (0, 4, 8, 16)


class ReceiverModel(FractionalDensity):
    def __init__(self, variant="endpoint"):
        super().__init__(variant if variant in ("time", "fourier") else "adaptive")
        self.peer_now = variant != "history"
        self.register_buffer("cuts", torch.zeros(3))
        self.register_buffer("bounds", torch.zeros(4, 2))
        self.edge = nn.Sequential(nn.Linear(6, 24), nn.Tanh(), nn.Linear(24, 1))
        self.context = nn.Sequential(nn.Linear(8, 16), nn.Tanh())
        self.mean_map = nn.Linear(16, 2, bias=False)
        nn.init.zeros_(self.mean_map.weight)
        self.noise = nn.Linear(16, 1)
        nn.init.zeros_(self.noise.weight)
        nn.init.zeros_(self.noise.bias)

    def parts(self, x, *, relation_details=False):
        h = x[:, :64].transpose(1, 2)
        base, s, p, order = super().distribution(h)
        details = [] if relation_details else None
        values, desc, ids, _ = self.candidates(x, h, base, s, details)
        d = torch.stack(desc, -2)
        # Smooth shared attention over past-estimated candidate alignments.
        alpha = self.edge(d).squeeze(-1).softmax(-1)
        direction = (torch.stack(values, -2) * alpha[..., None]).sum(-2)
        level = s[..., 0].log()
        summary = torch.cat(
            [
                h.mean(-1, True).asinh(),
                level[..., None],
                (alpha[..., None] * d).sum(-2),
            ],
            -1,
        )
        phi = self.context(summary)
        prec = p * (8 * (self.noise(phi) / 8).tanh()).exp()[..., None]
        bounds = self.bounds[torch.bucketize(level.contiguous(), self.cuts)]
        limits = (bounds - base.mean(-1, True)) / s
        parts = base, s, prec, order, phi, direction, limits, alpha, torch.cat(ids, -1)
        return (*parts, torch.stack(details, -2)) if relation_details else parts

    def candidates(self, x, h, base, s, details=None):
        b, c, _ = h.shape
        y = h[..., 16:48]
        yc = y - y.mean(-1, True)
        sy = (yc.square().mean(-1, True) + 1e-6).sqrt()
        values = []
        desc = []
        ids = []
        available = []
        for lag in LAGS:
            a = h[..., 16 - lag : 48 - lag]
            ac = a - a.mean(-1, True)
            sx = (ac.square().mean(-1, True) + 1e-6).sqrt()
            corr = (yc @ ac.mT / 32) / (sy * sx.mT)
            strength = corr.abs().masked_fill(
                torch.eye(c, device=h.device, dtype=torch.bool), -2
            )
            ix = strength.argmax(-1, True)
            coef = corr.gather(-1, ix)
            unique = (
                (strength.topk(2).values.diff().abs() > 1e-6)
                if c >= 2
                else torch.zeros_like(coef, dtype=torch.bool)
            )
            # For singleton input there are no observed peers.
            if c == 1:
                ix = torch.zeros_like(ix)
            sender = h.gather(1, ix.expand(-1, -1, 64))
            mx = a.mean(-1, True).gather(1, ix)
            sd = sx.gather(1, ix)

            def standard(z):
                return (z - mx) / sd

            verify = coef * sy * standard(sender[..., 48 - lag : 64 - lag]) + y.mean(
                -1, True
            )
            risk = (verify - h[..., 48:]).square().mean(-1, True) / (s.square() + 1e-8)
            indices = torch.arange(64 - lag, 72 - lag, device=h.device)
            visible = (indices < 64) | (self.peer_now and c > 1)
            # The gathered sender is distinct from the receiver; no receiver truth or
            # aggregate of current columns is used, including for coordinate choice.
            observed = sender.gather(2, indices.clamp_max(63).expand(b, c, -1))
            if self.peer_now and c > 1 and lag < 8:
                other = x[:, 64:].transpose(1, 2).gather(1, ix.expand(-1, -1, 8))
                observed = torch.where(
                    indices < 64, observed, other[..., (indices - 64).clamp_min(0)]
                )
            z = standard(observed)
            lev = 1 / 32 + z.square() / 32
            credibility = unique / (1 + risk * (1 + lev))
            estimate = (y.mean(-1, True) - base) / s + coef * (sy / s) * z
            values.append(torch.where(visible, credibility * estimate, 0.0))
            desc.append(
                torch.cat(
                    [
                        coef.abs(),
                        risk.log1p(),
                        (sy / s).log().clamp(-8, 8),
                        sd.log().clamp(-8, 8),
                        torch.full_like(coef, lag / 16),
                        torch.full_like(
                            coef, 1.0 if self.peer_now and c > 1 else min(lag, 8) / 8
                        ),
                    ],
                    -1,
                )
            )
            ids.append(ix)
            available.append(visible & unique)
            if details is not None:
                check_sender = sender[..., 48 - lag : 64 - lag]
                u = check_sender - check_sender.mean(-1, True)
                v = h[..., 48:] - h[..., 48:].mean(-1, True)
                check_corr = (u * v).mean(-1, True) / (
                    (u.square().mean(-1, True) + 1e-6)
                    * (v.square().mean(-1, True) + 1e-6)
                ).sqrt()
                mass = (visible & unique).float().mean(-1, True)
                details.append(
                    torch.cat(
                        (
                            mass,
                            (visible * credibility).mean(-1, True),
                            risk,
                            (coef - check_corr).abs(),
                            lev.amax(-1, True),
                            coef.abs(),
                        ),
                        -1,
                    )
                )
        return values, desc, ids, available

    def conditional(self, x):
        base, s, p, order, phi, d, limits, a, ids = self.parts(x)
        gains = 2 * self.mean_map(phi).tanh()
        offset = gains[..., :1] * d
        dc = offset.mean(-1, True)
        offset = (
            offset - dc + (dc + gains[..., 1:]).clamp(limits[..., :1], limits[..., 1:])
        )
        return base + s * offset, s, p, order, a, ids

    def forward(self, x):
        mu, s, p, *_ = self.conditional(x)
        r = (x[:, 64:].transpose(1, 2) - mu) / s
        q = (r[..., None, :] @ p @ r[..., None])[..., 0, 0]
        return ((q - torch.linalg.slogdet(p).logabsdet) / 16 + s[..., 0].log()).mean()


@lru_cache(20)
def parent(v, seed, domain="source", init="fresh"):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        m = ReceiverModel(v).cuda().eval()
    if init == "random":
        initialize(m, groups("source")["fit"])
        sha = hashlib.sha256(
            b"".join(t.cpu().numpy().tobytes() for t in m.state_dict().values())
        ).hexdigest()
        return m, sha
    path = OUT / "models" / domain / f"{v}_{seed}_{init}" / "selected.pt"
    sha = digest(path)
    assert sha == json.loads(path.with_name("receipt.json").read_text())["sha256"]
    m.load_state_dict(torch.load(path, weights_only=True))
    return m, sha


def fit(domain, v, seed, init):
    folder = OUT / "models" / domain / f"{v}_{seed}_{init}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "receipt.json").exists():
        return
    if domain == "synthetic":
        from .receiver_probe import synthetic_groups

        data = synthetic_groups()
    else:
        data = groups(domain)
    tic = time.monotonic()
    torch.manual_seed(seed)
    m = ReceiverModel(v).cuda()
    sha = None
    if init == "source":
        old, sha = parent(v, seed)
        m.load_state_dict(old.state_dict())
    initialize(m, data["fit"])
    rng = np.random.default_rng(88201)
    valid = (
        list(batches(data["select"], rng, 64))
        if domain != "SMD"
        else [next(batches([[r]], rng, 8)) for r in data["select"][0]]
    )
    optim = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=0.0001)
    gen = np.random.default_rng(seed)
    finger = hashlib.sha256()
    curves = []
    best = float("inf")
    at = 0
    cap = 1920 if domain in ("source", "synthetic") else 960
    for i in range(cap + 1):
        if i % 80 == 0:
            with torch.no_grad():
                loss = float(np.mean([m(w).item() for w in valid]))
            assert np.isfinite(loss)
            curves.append([i, loss])
            if loss < best:
                best, at = loss, i
                torch.save(m.state_dict(), folder / "selected.pt")
            if i >= 480 and i - at >= 400:
                break
        if i == cap:
            break
        optim.zero_grad(set_to_none=True)
        optim.param_groups[0]["lr"] = 0.001 * min(1, (i + 1) / 48)
        for w in batches(data["fit"], gen, 32 // len(data["fit"]), finger):
            (m(w) / len(data["fit"])).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 3, error_if_nonfinite=True)
        optim.step()
    write(
        folder / "receipt.json",
        dict(
            parent=sha,
            domain=domain,
            variant=v,
            seed=seed,
            init=init,
            steps=i,
            selected=at,
            curve=curves,
            plan=finger.hexdigest(),
            sha256=digest(folder / "selected.pt"),
            seconds=time.monotonic() - tic,
        ),
    )
    print(domain, v, seed, init, i, at, best, flush=True)


if __name__ == "__main__":
    for s in sys.argv[2:]:
        v, n, init = s.split(":")
        fit(sys.argv[1], v, int(n), init)
