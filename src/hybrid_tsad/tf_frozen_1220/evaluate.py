"""One label-bearing process, launched only after history seal."""

import time
import numpy as np
import pandas as pd
import torch
from .freeze import p, D, SRC, OUT, MODELS, files
from .paired import save, ideal, injected
from .alarms import evaluate


def shortfall():
    stats = []
    for k in p.SEEDS:
        d = p.ROOT / f"cache/{k}"
        cfg = p.read(d / "done.json")
        assert p.digest(d / "data.pt") == cfg["sha"]
        b = cfg["b"]
        rows = torch.load(d / "data.pt", map_location="cpu", weights_only=True)
        for i, (_, first, second) in enumerate(rows):
            task = i % 5
            yes, no = p.cfg()["pref"][task]

            def gap(x):
                t = x.view(-1, 3 if task < 3 else 4)
                return t[:, yes] - t[:, no]

            for cell, row in enumerate([first, second]):
                if row is None:
                    continue
                r = gap(row[3])
                h = r if task < 2 else gap(row[4])
                valid = h > 0
                severe = h > r + 2 * b
                both = valid & severe
                lb = (h - r - 2 * b).relu() / (2 * b)
                assert torch.equal(severe, lb > 0)
                stats.append(
                    dict(
                        seed=k,
                        kind=task,
                        step=i + 1,
                        cell=cell,
                        n=h.numel(),
                        eligible=valid.float().mean().item(),
                        bound_rate=severe.float().mean().item(),
                        lower=lb.mean().item(),
                        joint=both.float().mean().item(),
                        masked=(valid * lb).mean().item(),
                        intersection=int(both.sum()),
                    )
                )
    frame = pd.DataFrame(stats)
    trace = pd.read_csv(p.OUT / "trace.csv.gz")
    ids = ["seed", "kind", "step"]
    cols = ["eligible", "bound_rate", "lower"]
    m = frame.groupby(ids)[cols].mean()
    for n in (p.T, p.FK):
        old = trace[trace.model == n].set_index(ids)[cols].sort_index()
        np.testing.assert_allclose(old, m, atol=2e-6)
    g = frame.groupby(["seed", "kind"])
    stats = (
        g[cols + ["joint", "masked"]]
        .mean()
        .join(g[["n", "intersection"]].sum())
        .reset_index()
    )
    stats["joint_given_eligible"] = stats.joint / stats.eligible
    save("A_shortfall", stats)


def reuse():
    old = pd.read_csv(p.OUT / "mechanisms.csv.gz")
    subset = old[
        old.model.isin(MODELS)
        & (old.task.isin(["timing_v13", "ramp", "step", "v138", "shift"]))
    ]
    save("A_historical", subset)
    new = pd.read_csv(OUT / "A_mean.csv")
    matched = subset[subset.task == "v138"].merge(
        new, on=["seed", "model", "direction"], validate="1:1"
    )
    assert len(matched) == 48
    for i, j in [("auc_x", "auc_y"), ("tpr_at", "tpr"), ("fpr5", "fpr")]:
        np.testing.assert_allclose(matched[i], matched[j], atol=1e-12, rtol=0)


def main():
    start = time.time()
    seal = p.read(D / "sealed.json")
    assert files([D / f for f in seal["files"]]) == seal["files"]
    assert files([SRC / f for f in seal["code"]]) == seal["code"]
    assert start >= seal["time"]
    OUT.mkdir(exist_ok=True)
    a = np.load(D / "inputs.npz")
    pred = {k: np.load(D / f"pred{k}.npz") for k in p.SEEDS}
    clean, diagnostic = evaluate(a)
    print(diagnostic, flush=True)
    injected(a, pred, clean)
    ideal(a)
    reuse()
    shortfall()
    receipts = [
        p.read(D / (job + ".json"))
        for job in ["register", "prepare", *[f"forward{k}" for k in p.SEEDS]]
    ]
    cuts = p.read(D / "cuts.json")
    save("C_schedule", [dict(record=t, **s) for t, s in cuts["schedule"].items()])
    p.write(
        OUT / "verification.json",
        dict(
            seal=p.digest(D / "sealed.json"),
            start=start,
            seconds=time.time() - start,
            diagnostic=diagnostic,
            runs=receipts,
            history={n: cuts[n] for n in ["raw", "max_abs", "windows", "seconds"]},
        ),
    )
    print("verified", time.time() - start)


if __name__ == "__main__":
    main()
