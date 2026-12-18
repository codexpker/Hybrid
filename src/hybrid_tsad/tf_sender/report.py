"""Rebuild and seal all public scores before any public label access."""

import time
import shutil
import torch
import numpy as np
import pandas as pd
from ..tf_balance.report import FOLDERS as ARCHIVE
from ..conditional_response.report import public, COLS
from ..conditional_response.campaign import wait
from ..conditional_local_events.score import bounds, entries
from ..lag_masked.data import digest, write
from .campaign import NEW, COLUMNS
from .mechanisms import PAIRS, OUT, save
from .train import ROOT, PLAN, base, read, load, CONFIG, code

FOLDERS = {**ARCHIVE, **{m: ROOT / m for m in NEW}}
COMPARE = PAIRS + (("F", "P"), ("F", "B"))


def seal():
    OUT.mkdir(exist_ok=True, parents=True)
    plan = read(PLAN)
    assert plan["code"] == code() and plan["config"] == CONFIG
    shutil.copyfile(PLAN, OUT / "plan.json")
    old = read(base.ROOT / "release/identity.json")
    for m, f in ARCHIVE.items():
        assert digest(f / "Z.pt") == old[m]["checkpoint"]
        assert {p.stem: digest(p) for p in (f / "Z").glob("*.npy")} == old[m]["scores"]
    weights = {}
    for m in "HF":
        f = ROOT / m
        doc = read(f / "Z.json")
        assert doc["plan"] == digest(PLAN) and doc["stream"] == CONFIG["stream"]
        assert (
            digest(f / "Z.pt") == doc["sha"] and digest(f / "trace.csv") == doc["trace"]
        )
        assert len(pd.read_csv(f / "trace.csv")) == 1200
        for p in doc["probes"].values():
            assert all(
                p[k] == plan["reference"][k] for k in ("frozen", "own", "predictions")
            )
        weights[m] = doc["sha"]
        shutil.copyfile(f / "Z.json", OUT / (m + ".json"))
        shutil.copyfile(f / "trace.csv", OUT / (m + "_trace.csv"))
    for m in NEW:
        (ROOT / m / "Z").mkdir(exist_ok=True)
        old[m] = dict(checkpoint=weights[m[0]], scores={})
    parts = []
    for lane in range(4):
        d = read(ROOT / f"lane{lane}/done.json")
        assert (
            d["columns"] == COLUMNS
            and d["models"] == weights
            and len(d["records"]) == 67
        )
        parts.append({r["task"]: r for r in d["records"]})
    aux = ROOT / "coverage"
    aux.mkdir(exist_ok=True)
    hashes = {}
    errors = []
    for task, _, panels, identity in entries("Z"):
        blocks = []
        for lane, part in enumerate(parts):
            row = part[task]
            assert (row["start"], row["end"]) == bounds(*panels["public"], lane)
            p = ROOT / f"lane{lane}" / (task + ".npy")
            assert row["identity"] == identity and row["sha"] == digest(p)
            blocks.append(np.load(p))
        z = np.concatenate(blocks)
        tf = np.load(ARCHIVE["TF"] / "Z" / (task + ".npy"))
        errors.append(float(abs(tf - z[:, 0]).max()))
        for i, m in enumerate(NEW, 1):
            p = ROOT / m / "Z" / (task + ".npy")
            np.save(p, z[:, i])
            old[m]["scores"][task] = digest(p)
        p = aux / (task + ".npy")
        np.save(p, z[:, 4:])
        hashes[task] = digest(p)
    assert len(hashes) == 67 and max(errors) < 0.002
    write(OUT / "identity.json", dict(models=old, coverage=hashes, tf_max=max(errors)))
    print("sealed", max(errors))


@torch.no_grad()
def replay():
    start = time.monotonic()
    checks = {}
    for m in ("TF", *NEW):
        model = load(m)
        errs = []
        for task, get, panels, _ in entries("Z"):
            a, b = panels["public"]
            points = [a, b - 1]
            for k in (1, 2, 3):
                p = bounds(a, b, k)[0]
                points.extend([p - 1, p])
            x = get(np.array(points)).mT.contiguous()
            s = model(x, x.isfinite())["system"].cpu().numpy()
            z = np.load(FOLDERS[m] / "Z" / (task + ".npy"))[np.array(points) - a]
            errs.extend(abs(s - z).tolist())
        assert len(errs) == 536 and max(errs) < 0.002
        checks[m] = dict(n=len(errs), max_abs=max(errs), mean_abs=np.mean(errs))
    write(
        OUT / "replay.json",
        dict(
            checks=checks,
            seconds=time.monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
        ),
    )
    print("checked", checks)


def summary():
    u = pd.read_csv(OUT / "units.csv").set_index(["domain", "file"])
    prev = pd.read_csv(base.ROOT / "release/units.csv").set_index(["domain", "file"])
    assert u.index.equals(prev.index)
    np.testing.assert_allclose(u[list(ARCHIVE)], prev[list(ARCHIVE)], atol=1e-9)
    flag = prev[list("RBC")].lt(prev.TF, axis=0).all(1)
    out = []

    def group(d, k, q):
        z = q["F-TF"]
        positive = z.clip(lower=0)
        out.append(
            dict(
                domain=d,
                subset=k,
                n=len(q),
                TF=q.TF.mean(),
                H=q.H.mean(),
                F=q.F.mean(),
                F_ref=q["F-ref"].mean(),
                delta=z.mean(),
                median=z.median(),
                wins=(z > 0).sum(),
                ties=(z == 0).sum(),
                losses=(z < 0).sum(),
                median_info=q["F-H"].median(),
                top3_share=positive.nlargest(3).sum() / positive.sum()
                if positive.sum()
                else np.nan,
            )
        )

    for d, n in [("SMD", 17), ("SKAB", 20)]:
        x = u.loc[d]
        bad = flag.loc[d]
        assert bad.sum() == n
        group(d, "all", x)
        group(d, "prior_losses", x[bad])
        group(d, "others", x[~bad])
        if d == "SMD":
            group(d, "without_3_7", x.drop("machine-3-7"))
        else:
            for k, q in x.groupby(x.index.str.split("/").str[0]):
                group(d, k, q)
    save("subsets", out)
    save("units", u.assign(prior_loss=flag).reset_index())
    # Recompute all five contrasts from full-precision per-record metrics.
    raw = pd.concat(
        [pd.read_csv(f / "metrics.csv").assign(model=m) for m, f in FOLDERS.items()]
    )
    means = (
        raw.groupby(["model", "domain", "file"])[COLS]
        .mean()
        .groupby(["model", "domain"])
        .mean()
    )
    save(
        "delta_metrics",
        pd.concat(
            [
                (means.loc[a] - means.loc[b]).assign(contrast=a + "-" + b)
                for a, b in COMPARE
            ]
        ).reset_index(),
    )


def costs():
    rows = []
    for mode in ("TF", *NEW):
        for job in (
            ["controlled"]
            + ([] if mode == "TF" else ["mechanism", "holdout"])
            + (["Z"] if mode in ("H", "F") else [])
        ):
            rows.append((mode, job, read(ROOT / mode / (job + ".json"))))
    for i in range(4):
        rows.append(("shared", f"lane{i}", read(ROOT / f"lane{i}/done.json")))
    save(
        "cost",
        [
            dict(mode=m, job=k, seconds=d["seconds"], peak_bytes=d["peak_bytes"])
            for m, k, d in rows
        ],
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    for i in range(4):
        wait(ROOT / f"lane{i}/done.json")
    start = time.monotonic()
    seal()
    replay()
    public(folders=FOLDERS, pairs=COMPARE, save=save, reuse=ARCHIVE)
    summary()
    costs()
    write(OUT / "report.json", dict(seconds_with_replay=time.monotonic() - start))
    print("done")
