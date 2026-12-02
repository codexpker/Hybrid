"""Normal-reference residual conditionals with visibility-normalized sender evidence."""

import sys
import json
import time
import hashlib
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from .receiver_model import ReceiverModel
from .receiver_score import simple
from .anchored_cross import OUT
from .train import batches, digest, write
from .revision_tail import groups

ARMS = ("endpoint", "history", "joint", "time")


class AnchoredReceiver(ReceiverModel):
    def __init__(self, arm):
        super().__init__("time" if arm == "time" else "endpoint")
        self.peer_now = arm != "history"
        self.decoupled = arm != "joint"
        del self.noise
        self.register_buffer("variance", torch.ones(4))
        self.decode[-1] = nn.Linear(24, 8)
        self.precision_head = nn.Sequential(
            nn.Linear(54, 24), nn.GELU(), nn.Linear(24, 8)
        )
        self.lag_bias = nn.Parameter(torch.zeros(4))
        self.output_bias = nn.Parameter(torch.zeros(2))
        for layer in [self.decode[-1], self.precision_head[-1]]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def init_stats(self, domain):
        m, v = simple(domain)
        self.cuts.copy_(m.cuts)
        self.bounds.copy_(m.bounds)
        self.variance.copy_(v)

    def fields(self, x, stop=False):
        h = x[:, :64].transpose(1, 2)
        enc, s, re, im, order = self.encoded(h)
        ls = (h.var(-1, correction=0) + 0.01).log() / 2
        idx = torch.bucketize(ls.contiguous(), self.cuts)
        bounds = self.bounds[idx]
        last = h[..., -1:]
        center = last + (last.clamp(bounds[..., :1], bounds[..., 1:]) - last)
        base = center + s * self.decode(enc)
        vals, desc, ids, valid = self.candidates(x, h, base, s)
        d = torch.stack(desc, -2)
        logits = self.edge(d).squeeze(-1)
        # Context for the decoder is frozen during target adaptation. Per-lead weights below are trainable.
        ctx = self.context(
            torch.cat((h.mean(-1, True).asinh(), ls[..., None], d.mean(-2)), -1)
        )
        gains = self.mean_map(ctx)
        pi = torch.cat((enc, d.mean(-2)), -1)
        if stop:
            pi, re, im = pi.detach(), re.detach(), im.detach()
        weights = (6 * torch.tanh(self.precision_head(pi) / 6)).expm1()
        shape = torch.eye(8, device=x.device) + sum(
            torch.einsum("bki,bck,bkj->bcij", mat, weights, mat) for mat in (re, im)
        )
        return (
            base,
            s,
            torch.stack(vals, -2),
            logits,
            torch.stack(valid, -2),
            gains,
            bounds,
            shape,
            self.variance[idx],
            ls,
            order,
            ctx,
            center,
        )

    def mean(self, f, state=None, *, exact_anchor=True):
        base, s, d, logits, valid, gains, bounds = f[:7]
        # All-invalid rows abstain; unavailable candidates receive exactly zero mass.
        if state is None:
            lag, bias = self.lag_bias, self.output_bias
        else:
            lag, bias = state[-4:], state[32:34]
            gains = torch.nn.functional.linear(f[11], state[:32].reshape(2, 16))
        alpha = visible_weights(logits, lag, valid)
        gain = 2 * torch.tanh(gains + bias)
        mu = base + s * (gain[..., :1] * (alpha * d).sum(-2) + gain[..., 1:])
        dc = mu.mean(-1, True)
        projected = mu + (dc.clamp(bounds[..., :1], bounds[..., 1:]) - dc)
        if exact_anchor:
            # A repeated reference is already feasible. Re-averaging its eight
            # identical floats and re-clipping can round it a second time.
            center = f[12]
            same = (mu == center).all(-1, keepdim=True)
            return torch.where(
                same, center + (projected - projected.detach()), projected
            )
        return projected

    def conditional(self, x):
        """Return physical mean/precision, historical order and per-lead lag weights."""
        f = self.fields(x)
        return (
            self.mean(f),
            f[7] / f[8][..., None, None],
            f[10],
            visible_weights(f[3], self.lag_bias, f[4]),
        )

    def forward(self, x):
        mean, nll = self.losses(x)
        return nll + mean if self.decoupled else nll

    def losses(self, x, separate=None):
        if separate is None:
            separate = self.decoupled
        f = self.fields(x, stop=separate)
        err = x[:, 64:].transpose(1, 2) - self.mean(f, exact_anchor=False)
        var = f[8]
        mean = (err.square().mean(-1) / var).mean() / 2
        r = err.detach() if separate else err
        q = physical_energy(r, f[7], var)
        nll = ((q - torch.linalg.slogdet(f[7]).logabsdet) / 16 + 0.5 * var.log()).mean()
        return mean, nll


def physical_energy(r, shape, var):
    # At identity reproduce the archived sum-of-squares arithmetic exactly.
    delta = shape - torch.eye(r.size(-1), device=r.device)
    return (
        r.square().sum(-1) + (r.unsqueeze(-2) @ delta @ r.unsqueeze(-1))[..., 0, 0]
    ) / var


def visible_weights(logits, bias, mask):
    a = (logits + bias)[..., None].expand_as(mask).masked_fill(~mask, -1e20)
    return a.softmax(-2) * mask


@lru_cache(16)
def parent(arm, seed, domain="source", init="fresh"):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        m = AnchoredReceiver(arm).cuda().eval()
    if init == "random":
        m.init_stats(domain)
        sha = hashlib.sha256(
            b"".join(t.cpu().numpy().tobytes() for t in m.state_dict().values())
        ).hexdigest()
    else:
        path = OUT / "models" / domain / f"{arm}_{seed}_{init}" / "selected.pt"
        sha = digest(path)
        assert sha == json.loads(path.with_name("receipt.json").read_text())["sha256"]
        m.load_state_dict(torch.load(path, weights_only=True))
    return m, sha


def fit(arm, seed, domain="source", init="fresh"):
    folder = OUT / "models" / domain / f"{arm}_{seed}_{init}"
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "receipt.json").exists():
        return
    tic = time.monotonic()
    torch.manual_seed(seed)
    m = AnchoredReceiver(arm).cuda()
    sha = None
    if init == "source":
        old, sha = parent(arm, seed)
        m.load_state_dict(old.state_dict())
    m.init_stats(domain)
    data = groups(domain)
    rng = np.random.default_rng(88201)
    valid = (
        list(batches(data["select"], rng, 64))
        if domain != "SMD"
        else [next(batches([[r]], rng, 8)) for r in data["select"][0]]
    )
    optim = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=0.0001)
    meanpars = [
        p for n, p in m.named_parameters() if not n.startswith("precision_head.")
    ]
    precpars = list(m.precision_head.parameters())
    gen = np.random.default_rng(seed)
    finger = hashlib.sha256()
    curve = []
    best = float("inf")
    at = 0
    cap = 6400 if domain == "source" else 3200
    for i in range(cap + 1):
        if i % 160 == 0:
            with torch.no_grad():
                mse, nll = np.array(
                    [[z.item() for z in m.losses(w)] for w in valid]
                ).mean(0)
            assert np.isfinite([nll, mse]).all()
            curve.append((i, mse, nll))
            if nll < best:
                best, at = nll, i
                torch.save(m.state_dict(), folder / "selected.pt")
            if i >= 960 and i - at >= 800:
                break
            if i % 800 == 0:
                print(arm, seed, domain, i, nll, at, flush=True)
        if i == cap:
            break
        optim.zero_grad(set_to_none=True)
        optim.param_groups[0]["lr"] = 0.001 * min(1, (i + 1) / 48)
        for w in batches(data["fit"], gen, 32 // len(data["fit"]), finger):
            mse, nll = m.losses(w)
            ((nll + (mse if m.decoupled else 0)) / len(data["fit"])).backward()
        for pars in [meanpars, precpars]:
            torch.nn.utils.clip_grad_norm_(pars, 3, error_if_nonfinite=True)
        optim.step()
    write(
        folder / "receipt.json",
        dict(
            variant=arm,
            seed=seed,
            domain=domain,
            init=init,
            parent=sha,
            selected=at,
            steps=i,
            curve=curve,
            plan=finger.hexdigest(),
            sha256=digest(folder / "selected.pt"),
            seconds=time.monotonic() - tic,
        ),
    )


if __name__ == "__main__":
    for spec in sys.argv[1:]:
        arm, seed, domain, init = spec.split(":")
        fit(arm, int(seed), domain, init)
