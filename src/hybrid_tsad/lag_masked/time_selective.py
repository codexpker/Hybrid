"""Frozen S window reliability. Adaptation never imports labels or QUERY scores."""

from pathlib import Path
import sys
import time
import numpy as np
import torch
from . import time_balance as base
from .time_balance import (
    ref,
    load,
    read,
    write,
    digest,
    Source,
    Graph,
    evaluation_masks,
)
from .time_selective_weight import (
    features,
    weight as weight,
    COLS as COLS,
    WEIGHTS as WEIGHTS,
)

ROOT = Path("results/lag_masked_time_selective_v1")
JOBS = [(d, s, "U4") for d in ("SMD", "PSM") for s in ref.SEEDS]


def folder(d, s, k="U4"):
    assert k == "U4"
    return ROOT / d / str(s) / k


def checkpoint(d, s, k):
    return folder(d, s) / "final.pt" if k == "U4" else base.checkpoint(d, s, k)


def bank(d, s, k, t):
    if k == "U4":
        return folder(d, s) / "scores" / (t + ".npz")
    from .time_balance_score import bank as previous

    return previous(d, s, k, t)


def measure(m, batches):
    out = []
    for i, x in enumerate(batches):
        n = len(x)
        if not i:
            masks = evaluation_masks(x.size(-1), "cuda")
            size = n
            f = Graph(lambda y: features(m, y, masks), x)
            direct = features(m, x[:2], masks)[0]
            # Replacing every hidden value in a single view must have no effect.
            h = masks[0].expand(2, -1, -1)
            alt = x[:2].masked_fill(h.repeat_interleave(16, -1).mT, 19.0)
            a, u = m.view(x[:2], h, diagnose=True)
            b, v = m.view(alt, h, diagnose=True)
            for left, r in [(a, b), (u["past"], v["past"]), (u["own"], v["own"])]:
                torch.testing.assert_close(left, r, rtol=0, atol=0)
        if n < size:
            x = torch.cat((x, x[:1].expand(size - n, -1, -1)))
        y = f(x)[0][:n]
        if not i:
            torch.testing.assert_close(y[:2], direct, rtol=2e-4, atol=3e-5)
        out.append(y)
        if i % 200 == 0:
            print(i, size, x.size(-1), flush=True)
    a = torch.cat(out).cpu().numpy()
    assert np.isfinite(a).all()
    return a


@torch.no_grad()
def calibrate(s):
    start = time.monotonic()
    _, parent = ref.init(s)
    src = Source()
    path = checkpoint("PSM", s, "S")
    m, _ = load(path)
    assert not m.training and m.cell == "C"
    data = []
    # fixed equal-size strata from FIT, not SELECT
    for j in (0, 1):
        panel = src.panel("fit", j, 512)
        panel = [panel[i] for i in np.linspace(0, len(panel) - 1, 256, dtype=int)]
        assert len(set(panel)) == 256
        ids, ends = map(np.asarray, zip(*panel))
        a = measure(
            m,
            (
                torch.as_tensor(
                    src.windows(j, ids[i : i + 8], ends[i : i + 8]), device="cuda"
                )
                for i in range(0, len(ids), 8)
            ),
        )
        data.append(a)
        np.savez(ROOT / f"fit{s}_{j}.npz", ids=ids, ends=ends, values=a)
    low, med, high = np.quantile(np.vstack(data)[:, :3], [0.25, 0.5, 0.75], axis=0)
    plan = src.schedule(s, "adapt", 2000, 8)[1]
    cfg = dict(
        seed=s,
        parent=parent,
        teacher=digest(path),
        plan=plan,
        center=med.tolist(),
        scale=np.maximum(high - low, 1e-6).tolist(),
        features=COLS,
        seconds=time.monotonic() - start,
    )
    print(cfg, flush=True)
    write(ROOT / f"fit{s}.json", cfg)


@torch.no_grad()
def prepare(d, s, k, explain=False):
    start = time.monotonic()
    fit = read(ROOT / f"fit{s}.json")
    path = checkpoint(d, s, "S")
    assert digest(path) == fit["teacher"]
    m, _ = load(path)
    assert not m.training
    pool = ref.Pool(d)
    dest = folder(d, s)
    dest.mkdir(parents=True, exist_ok=True)
    if explain:
        # Post-training PSM event profile only. Never read by the trainer.
        assert d == "PSM" and all(checkpoint(*j).exists() for j in JOBS)
        a, b = pool.details[d]["query"]
        idx = np.column_stack((np.zeros(b - a, int), np.arange(a, b)))
        name = "post"
    else:
        idx, inv = np.unique(
            np.stack([pool.ids.ravel(), pool.ends.ravel()], 1),
            axis=0,
            return_inverse=True,
        )
        name = "adapt"
    file = dest / (name + ".npz")
    assert not file.exists()
    x = measure(
        m,
        (
            pool.batch(u[:, 0], u[:, 1])
            for u in (idx[i : i + 48] for i in range(0, len(idx), 48))
        ),
    )
    w = weight(x, fit)
    assert np.isfinite(w).all() and w[:, -1].min() >= 0.2 and w[:, -1].max() <= 1
    np.savez(
        file,
        keys=idx,
        values=x,
        weights=w,
        slots=inv.reshape(2000, 16) if not explain else np.empty(0),
    )
    write(
        file.with_suffix(".json"),
        dict(
            domain=d,
            seed=s,
            teacher=fit["teacher"],
            fit=digest(ROOT / f"fit{s}.json"),
            plan=pool.identity["plan"],
            columns=COLS + WEIGHTS,
            count=len(idx),
            avg=float(w[:, -1].mean()),
            seconds=time.monotonic() - start,
            sha=digest(file),
        ),
    )
    print(read(file.with_suffix(".json")), flush=True)


def plan_weights(d, s):
    file = folder(d, s) / "adapt.npz"
    rec = read(file.with_suffix(".json"))
    pool = ref.Pool(d)
    assert rec["plan"] == pool.identity["plan"] and rec["sha"] == digest(file)
    assert rec["fit"] == digest(ROOT / f"fit{s}.json")
    with np.load(file) as f:
        np.testing.assert_array_equal(
            f["keys"][f["slots"]], np.stack([pool.ids, pool.ends], 2)
        )
        return torch.as_tensor(f["weights"][f["slots"], -1], device="cuda")


if __name__ == "__main__":
    torch.set_num_threads(1)
    action, i = sys.argv[1], int(sys.argv[2])
    if action == "fit":
        calibrate(i)
    elif action in ("prepare", "post"):
        prepare(*JOBS[i], explain=action == "post")
    elif action == "train":
        d, s, k = JOBS[i]
        base.run(d, s, k, selective=(ROOT, folder(d, s), plan_weights(d, s)))
