"""Run register, prepare, forward SEED (parallel), seal, then a separate evaluation process."""

import sys, time
from pathlib import Path
import numpy as np
import torch
from ..tf_five.numeric import records, numeric
from ..tf_five.training import Graph
from ..tf_five.score import chunk
from ..tf_local_v13 import plan as p, real, banks
from ..tf_local_v13.panel import Panel
from ..conditional_response.features import read as paired, EPS
from ..tf_multiscale.model import raw_inputs, statistics, reference
from ..tf_pool.scores import weak

D = Path("results/tf_frozen_1220")
SRC = Path(__file__).parent
OUT = D / "release"
MODELS = ["Z0", p.F, p.L, p.T]
ALL = ["W", "W1"] + MODELS
MAPPING = Path(
    "preparations/left_multievent_mixed_u_20261111_v1/OFFICIAL_31_CHANNEL_MAPPING.json"
)
SEAL = "4b7d83f502ed5cb76aabb1bd57a397f82d707bbf332b3798f6207c27f7e85669"


def files(xs):
    return {x.name: p.digest(x) for x in xs}


def register():
    assert not (D / "lock.json").exists()
    assert real.gate() == SEAL
    assert (
        p.digest(p.OUT / "index.json")
        == "445b24472492e47e9d1bc385c265217e5fb9c028fca7493a1fe1d1a50b877365"
    )
    axes = {
        f"{k}_{mode}": p.digest(p.ROOT / f"{mode}_{k}.json")
        for k in p.SEEDS
        for mode in ("query", "public")
    }
    plan = list(records())
    assert len(plan) == 67
    p.write(
        D / "lock.json",
        dict(
            base="738f6462c3aadbab258d0433800ccee0e41b30c2",
            stamp=time.time(),
            seal=SEAL,
            axes=axes,
            plan=plan,
            seed=20261220,
            mapping=p.digest(MAPPING),
            weak=p.read(p.ROOT / "lock.json")["bank"]["weak"],
            protocol=p.digest(SRC / "protocol.md"),
            models=ALL,
            steps=0,
        ),
    )


def refit(x):
    z, v, _, raw, _ = raw_inputs(x, x.isfinite())
    stats, ok, _ = statistics(z, v, False)
    legal = ok & ~torch.eye(
        x.shape[1], device=x.device, dtype=torch.bool
    ).repeat_interleave(7, 1)
    return reference(raw, v, stats, legal), raw, v


def evidence(b):
    return torch.stack(
        [torch.stack([s, l[:, 0]], 1) for s, l in weak(refit(b)[0], True)], 1
    )[:, :, 0]


def select(name, b):
    ref, raw, v = refit(b)
    x = paired(raw, ref.sender, ref.lag, 32, 160)
    y = raw[..., 32:160]
    mask = paired(v, ref.sender, ref.lag, 32, 160) & v[..., 32:160]

    def mean(t):
        return (t * mask).sum(-1) / mask.sum(-1).clamp_min(1)

    x = x - mean(x)[..., None]
    dy = y - mean(y)[..., None]
    beta = mean(x * dy) / torch.where(ref.ok, mean(x * x), 1.0)
    sy = mean(dy.square()).sqrt()
    sd = mean((dy - beta[..., None] * x).square()).sqrt()
    scale = torch.maximum(sd, 0.05 * sy).clamp_min(EPS)
    torch.testing.assert_close(scale[ref.ok], ref.levels[..., 5][ref.ok].sinh())
    domain = real.domain(name)
    if domain == "SWAT":
        m = sorted(
            [r for r in p.read(MAPPING)["mapping"] if not r["removed"]],
            key=lambda r: r["retained_index"],
        )
        types = [
            r["raw_name"].strip().startswith(("FIT", "AIT", "LIT", "DPIT", "PIT"))
            for r in m
        ]
        assert len(types) == 31 and sum(types) == 25
        kind = torch.tensor(types, device=b.device).expand_as(sy)
    elif domain == "SKAB":
        assert b.shape[1] == 8
        kind = torch.ones_like(ref.ok)
    else:
        h = (
            b[..., 32:160]
            .nan_to_num(nan=torch.inf, posinf=torch.inf, neginf=torch.inf)
            .sort(-1)
            .values
        )
        kind = (
            h[..., 0].isfinite().long()
            + ((h[..., 1:] != h[..., :-1]) & h[..., 1:].isfinite()).sum(-1)
        ) >= 16
    valid = ref.ok & (ref.sender != torch.arange(b.shape[1], device=b.device))
    checks = [kind, valid, ref.mask[..., -8:].all(-1), sy > EPS, sd > EPS]
    stages = torch.stack(checks, -1).long().cumprod(-1).bool()
    return [
        i.cpu().numpy()
        for i in (stages, scale, sd, ref.levels[..., 6], ref.sender, ref.lag)
    ]


def panel(j, name, lo, hi, origin, get):
    first = lo if name.startswith("sk_") else origin + 191
    ends = np.arange(first, hi, 192)
    data = []
    for start in range(0, len(ends), 128):
        e = ends[start : start + 128]
        b = get(e)
        stages, scale, sd, rho, sender, lag = select(name, b)
        for i, end in enumerate(e):
            ix = np.flatnonzero(stages[i, :, -1])
            s = stages[i].sum(0)
            cols = [
                int(end),
                b.shape[1],
                *s.tolist(),
                int(((scale[i] > sd[i]) & stages[i, :, -1]).sum()),
            ]
            if not len(ix):
                data.append(cols + [-1, 0, 0, 0, -1, -1])
            else:
                rng = np.random.default_rng(
                    np.random.SeedSequence([20261220, j, int(end) - 191])
                )
                a = rng.choice(ix)
                data.append(
                    cols
                    + [a, scale[i, a], sd[i, a], rho[i, a], sender[i, a], lag[i, a]]
                )
    meta = np.array(data)
    ok = meta[:, 8] >= 0
    if not ok.any():
        return meta, None, None
    m = meta[ok]
    raw = get(m[:, 0].astype(int))
    i = torch.arange(len(m), device=raw.device)
    a = torch.as_tensor(m[:, 8], device=raw.device).long()
    delta = torch.as_tensor(m[:, 9], device=raw.device).float() * 0.35
    cells = raw[:, None].repeat(1, 3, 1, 1)
    for k, sign in ((1, 1), (2, -1)):
        cells[i, k, a, -8:] += sign * delta[:, None]
        diff = cells[:, k].nan_to_num() != raw.nan_to_num()
        assert diff.sum() == 8 * len(m) and diff[i, a, -8:].all()
    scores = []
    for x in cells.flatten(0, 1).split(128):
        vals = weak(refit(x)[0], True)
        scores.append(
            torch.cat(
                [
                    torch.stack([v for v, l in vals], 1),
                    torch.stack([l for v, l in vals], 2).flatten(1),
                ],
                1,
            )
        )
    res = torch.cat(scores).view(len(m), 3, -1)
    local = res[:, :, 2:].reshape(len(m), 3, -1, 2)[i, :, a]
    return meta, cells.cpu().numpy(), torch.cat([res[:, :, :2], local], 2).cpu().numpy()


def ideal():
    out = {}
    for i in range(6):
        b, ids = banks.weak("v13", i)
        x = torch.from_numpy(b[:3]).flatten(0, 1).cuda()
        out[f"a{i}"] = (
            torch.cat([evidence(z) for z in x.split(128)])
            .view(3, 2048, 2)
            .cpu()
            .numpy()
        )
        for k in p.SEEDS:
            d = p.ROOT / f"scores/{k}/controlled"
            bank = np.load(d / "bank.npz")
            keys = p.read(d / "done.json")["names"]
            assert np.array_equal(ids, bank[f"receiver_v13_{i}"])
            out[f"a{i}_{k}"] = bank[f"v13_{i}"][:3, :, [keys.index(n) for n in MODELS]]
    return out


@torch.no_grad()
def prepare():
    lock = p.read(D / "lock.json")
    assert lock["mapping"] == p.digest(MAPPING)
    a = ideal()
    for j, (name, (lo, hi), o, h, f) in enumerate(lock["plan"]):
        meta, x, y = panel(j, name, lo, hi, o, numeric(name, o, h, f))
        a["m" + name] = meta
        if x is not None:
            a["x" + name] = x
            a["s" + name] = y
        print(name, len(meta), (meta[:, 8] >= 0).sum(), flush=True)
    np.savez(D / "inputs.npz", **a)


@torch.no_grad()
def forward(k):
    a = np.load(D / "inputs.npz")
    out = {}
    panel = Panel(k)
    last = None
    errors = []
    for t, r in real.axis(k, "public").items():
        if "x" + t not in a:
            continue
        x = torch.from_numpy(a["x" + t]).cuda()
        c = x.shape[2]
        bs = 2048 // c
        if c != last:
            graph = None
            torch.cuda.empty_cache()
            graph = Graph(lambda z: panel(z), torch.randn(bs, c, 192, device=x.device))
            last = c
        y = torch.cat(
            [graph(chunk(z, bs))[0][: len(z)] for z in x.flatten(0, 1).split(bs)]
        )
        y = (
            y[:, [panel.keys.index(i) for i in MODELS]]
            .view(len(x), 3, -1)
            .cpu()
            .numpy()
        )
        meta = a["m" + t]
        ends = meta[meta[:, 8] >= 0, 0].astype(int)
        use = ends >= r["lo"]
        if use.any():
            old = real.get_scores(r, MODELS)[ends[use] - r["lo"]]
            err = float(abs(y[use, 0] - old).max())
            assert err < 2e-5, (err, t)
            errors.append(err)
        assert np.isfinite(y).all()
        out[t] = y
        print(t, len(y), max(errors), flush=True)
    np.savez(D / f"pred{k}.npz", **out)
    return dict(
        max_abs=max(errors),
        windows=sum(map(len, out.values())),
        peak=torch.cuda.max_memory_allocated(),
    )


def main():
    task, *args = sys.argv[1:]
    start = time.time()
    if task != "register":
        assert not (D / "sealed.json").exists()
        assert p.digest(SRC / "protocol.md") == p.read(D / "lock.json")["protocol"]
    name = task + "".join(args)
    detail = globals()[task](*map(int, args))
    p.write(
        D / (name + ".json") if task != "seal" else D / "closing.json",
        dict(
            job=name,
            start=start,
            seconds=time.time() - start,
            code=p.digest(Path(__file__)),
            detail=detail,
        ),
    )


if __name__ == "__main__":
    main()
