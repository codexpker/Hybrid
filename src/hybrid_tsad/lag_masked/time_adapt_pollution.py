"""Post-hoc five-update intervention. Never writes a model or selects a score."""

import time
from itertools import islice
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from .time_adapt import (
    Pool,
    SEEDS,
    DOMAINS,
    paths,
    ck,
    load,
    read,
    digest,
    tr,
    INPUT,
    write,
)
from .time_adapt_score import Scorer
from .fusion_evaluate import labels

RATES = (0, 5, 10, 20, 30)


def clean(y, ends):
    sums = np.r_[0, np.cumsum(y > 0)]
    return sums[ends + 1] == sums[ends - 191]


def proposals(pool):
    # No query observation or label participates in resampling.
    ids = pool.ids[-5:].ravel()
    normal = np.empty(80, dtype=int)
    dirty = normal.copy()
    valid = []
    rng = np.random.default_rng(843504)
    for j, t in enumerate(pool.names):
        info = pool.details[t]
        u = np.unique(np.load(INPUT / t / "plan.npz")["u"])
        assert max(u) < info["query"][0] - 191
        good = clean(np.asarray(labels(t))[: int(max(u)) + 1], u)
        slots = np.where(ids == j)[0]
        assert good.any()
        normal[slots] = rng.choice(u[good], len(slots), replace=good.sum() < len(slots))
        if (~good).any():
            valid.extend(slots)
            dirty[slots] = rng.choice(
                u[~good], len(slots), replace=(~good).sum() < len(slots)
            )
    order = rng.permutation(valid)
    assert len(order) >= 24
    designs = {}
    for rate in RATES:
        ends = normal.copy()
        changed = order[: rate * 80 // 100]
        ends[changed] = dirty[changed]
        assert (ends != normal).sum() * 100 == rate * 80
        designs[rate] = ends.reshape(5, 16)
    return designs


class Replay:
    def __init__(self, pool, ends):
        self.pool = pool
        self.ends = ends
        self.plan = {"u": np.arange(2000)}

    def get(self, idx):
        return self.pool.batch(self.pool.ids[idx], self.ends[idx - 1995])


def perform(path, seed, src, target, blocks, config):
    tr.E.configure(44000 + seed)
    m, state = load(path)
    assert state["step"] == 1995 and m.cell == "C"
    opt = tr.optimizer(m)
    opt.load_state_dict(state["optimizer"])
    v = tr.vectors(m).clone()
    rows = []
    for step, block in enumerate(blocks, 1995):
        opt.zero_grad(set_to_none=True)
        row = tr.native(m, src, target, step, seed)
        tr.aux_grad(m, block, step % 5, config["scale"], config["weight"]["Generic"])
        g = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        rows.append(
            dict(
                step=step + 1,
                grad=float(g),
                move=float((tr.vectors(m) - v).norm()),
                **row,
            )
        )
    return m, rows


@torch.no_grad()
def sample(model, pool, rate, seed, domain):
    size = 8192 if domain == "PSM" else 1024
    runner = Scorer(model, pool.records[0].shape[1])
    frames = []
    for j, t in enumerate(pool.names):
        info = pool.details[t]
        a, b = info["query"]
        idx = np.linspace(a, b - 1, size, dtype=int)
        x = torch.as_tensor(
            np.array(pool.records[j]), device="cuda", dtype=torch.float32
        )
        v, _ = runner(x, idx - info["origin"])
        truth = np.asarray(labels(t)) > 0
        pos = truth[idx]
        norm = clean(truth, idx)
        assert norm.any()
        row = dict(
            seed=seed,
            domain=domain,
            task=t,
            rate=rate,
            n=len(idx),
            positives=int(pos.sum()),
            normal=int(norm.sum()),
            AP=np.nan,
            ROC_AUC=np.nan,
        )
        if 0 < sum(pos) < len(pos):
            row.update(
                AP=average_precision_score(pos, v[:, 0]),
                ROC_AUC=roc_auc_score(pos, v[:, 0]),
            )
        for key, mask in [("clean", norm), ("event", pos)]:
            for k, col in [
                ("score", 0),
                ("own2", 3),
                ("joint2", 4),
                ("absolute", 5),
                ("cosine", 6),
            ]:
                row[key + "_" + k] = (
                    float(v[mask, col].astype(float).mean()) if mask.any() else np.nan
                )
            row[key + "_G"] = row[key + "_own2"] - row[key + "_joint2"]
        frames.append(row)
    return frames


def replay(domain, seed, verify_only=False):
    base = paths(domain, seed)
    start = time.monotonic()
    info = read(base / "verified.json")
    end = ck(domain, seed, "U")
    assert digest(end) == info["checkpoint"]
    pool = Pool(domain)
    assert info["target"] == pool.identity["plan"]
    cfg = read(base / "real/fixed.json")
    path = end.with_name("step1995.pt")
    assert digest(base / "real/fixed.json") == info["config"]
    source = tr.Source()
    plan, sha = source.schedule(seed, "adapt", 2000, 8)
    assert sha == cfg["plan"]
    blocks = [
        [
            (torch.as_tensor(b[0], device="cuda"), torch.as_tensor(b[2], device="cuda"))
            for b in pair
        ]
        for pair in islice(zip(*tr.pools("real", 2)), 1995, 2000)
    ]
    assert len(blocks) == 5

    def go(target):
        return perform(path, seed, (source, plan), target, blocks, cfg)

    m, trace = go(pool)
    final, _ = load(end)
    # key.bias adds one common logit shift within every masked softmax row.
    # Record it separately because roundoff in its vanishing gradient affects Adam.
    import json

    ref = json.loads(end.with_name("curve.jsonl").read_text().splitlines()[-1])
    for k in ("grad", "source0", "source1", "target"):
        np.testing.assert_allclose(trace[-1][k], ref[k], atol=2e-6, rtol=2e-5)
    other = 0.0
    for k, t in m.state_dict().items():
        if k == "read.key.bias":
            continue
        torch.testing.assert_close(t, final.state_dict()[k], atol=2e-6, rtol=2e-5)
        if t.is_floating_point():
            other = max(other, float((t - final.state_dict()[k]).abs().max()))
    error = float((tr.vectors(m) - tr.vectors(final)).abs().max())
    with torch.no_grad():
        x = pool.get(pool.plan["u"][160])
        a, b = m.score(x), final.score(x)
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
        write(
            base / "equivalence.json",
            dict(
                domain=domain,
                seed=seed,
                key_bias=float((m.read.key.bias - final.read.key.bias).abs().max()),
                other=other,
                score=float((a - b).abs().max()),
                step2000=trace[-1],
            ),
        )
    if verify_only:
        return
    print(domain, seed, "replay", error, flush=True)
    values = []
    changes = []
    reference = None
    batches = proposals(pool)
    for rate, ids in batches.items():
        m, rows = go(Replay(pool, ids))
        if reference is None:
            reference = tr.vectors(m).clone()
        dist = float((tr.vectors(m) - reference).norm())
        changes.extend(
            [
                dict(domain=domain, seed=seed, rate=rate, **row, final_from_clean=dist)
                for row in rows
            ]
        )
        values.extend(sample(m, pool, rate, seed, domain))
        print(domain, seed, rate, "%", dist, flush=True)
    np.savez(
        base / "controlled.npz",
        devices=pool.ids[-5:],
        **{str(k): v for k, v in batches.items()},
    )
    pd.DataFrame(values).to_csv(base / "controlled.csv", index=False)
    pd.DataFrame(changes).to_csv(base / "movement.csv", index=False)
    write(
        base / "replay.json",
        dict(
            seed=seed,
            domain=domain,
            seconds=time.monotonic() - start,
            state=digest(path),
            control=digest(base / "controlled.npz"),
            original_error=error,
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    while True:
        ready = True
        for seed in SEEDS:
            for d in DOMAINS:
                root = paths(d, seed)
                if (root / "replay.json").exists():
                    continue
                if not (root / "verified.json").exists():
                    ready = False
                    continue
                try:
                    (root / "controlled.lock").touch(exist_ok=False)
                except FileExistsError:
                    continue
                replay(d, seed)
        if ready:
            break
        time.sleep(10)
