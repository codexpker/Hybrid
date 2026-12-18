"""Public scoring audit, replay, and (only after sealing) event analysis."""

import json
import time
import shutil
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from ..conditional_local_events.score import merge, bounds
from ..conditional_response.report import public, P, entries
from ..conditional_response.checks import graph_test
from ..lag_masked.data import digest, write
from .analysis import MODES, PAIRS, save, OUT
from .train import CONFIG, ROOT, PLAN, load, parent, code, verify

FOLDERS = {"P": P, "TF": parent.ROOT / "TF", **{m: ROOT / m for m in "RBC"}}


def read(p):
    return json.loads(p.read_text())


def seal():
    OUT.mkdir(exist_ok=True, parents=True)
    plan = read(PLAN)
    assert plan["code"] == code() and plan["config"] == CONFIG
    shutil.copyfile(PLAN, OUT / "plan.json")
    old = read(parent.ROOT / "release/identity.json")
    records = {}
    traces = {}
    for m, f in FOLDERS.items():
        meta = read(f / "Z.json")
        assert digest(f / "Z.pt") == meta["sha"]
        if m in "RBC":
            assert meta["plan"] == digest(PLAN) and meta["before"] == plan["initial"]
            assert meta["stream"] == plan["audit"]["hashes"]["R" if m == "R" else "BC"]
            assert all(
                meta["after"][k] == meta["before"][k] for k in ("condition", "frozen")
            )
            assert digest(f / "trace.csv") == meta["trace"]
            t = pd.read_csv(f / "trace.csv")
            assert len(t) == 1200 and np.isfinite(t).all().all()
            assert (t.pair > 0).sum() == (0 if m == "R" else 200)
            assert (t.loc[t.step % 6 != 0, "pair"] == 0).all()
            np.testing.assert_allclose(
                t.total, t.base + (0.5 if m == "C" else 0) * t.pair, rtol=1e-6
            )
            traces[m] = t
            shutil.copyfile(f / "trace.csv", OUT / (m + "_trace.csv"))
            merge(folder=f, include_mechanisms=False)
        scores = {p.stem: digest(p) for p in sorted((f / "Z").glob("*.npy"))}
        assert scores.keys() == old["TF"]["scores"].keys() and len(scores) == 67
        records[m] = dict(checkpoint=meta["sha"], scores=scores)
        if m in ("P", "TF"):
            assert records[m] == old[m]
        shutil.copyfile(f / "Z.json", OUT / (m + ".json"))
    for m in "BC":
        pd.testing.assert_frame_equal(traces["R"].iloc[:5], traces[m].iloc[:5])
    assert traces["B"].base.iloc[5] == traces["C"].base.iloc[5]
    write(OUT / "identity.json", records)


@torch.no_grad()
def replay():
    start = time.monotonic()
    torch.manual_seed(2025)
    checks = {}
    for m in "RBC":
        model = load(m)
        errors = []
        for task, get, panels, _ in entries("Z"):
            a, b = panels["public"]
            points = [a, b - 1]
            for k in (1, 2, 3):
                p = bounds(a, b, k)[0]
                points.extend([p - 1, p])
            x = get(np.array(points)).mT.contiguous()
            s = model(x, x.isfinite())["system"].cpu().numpy()
            z = np.load(ROOT / m / "Z" / (task + ".npy"))[np.array(points) - a]
            errors.extend(abs(s - z).tolist())
        assert len(errors) == 536 and max(errors) < 0.002
        checks[m] = dict(
            n=len(errors), max_abs=max(errors), graph=graph_test(model), **verify(model)
        )
    write(
        OUT / "reproduction.json",
        dict(
            checks=checks,
            seconds=time.monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
        ),
    )
    print("replay", checks)


def detail():
    from ..lag_masked.fusion_evaluate import labels, events

    rows = []
    for task, get, panels, _ in entries("Z"):
        if task not in ("PSM", "SWAT"):
            continue
        a, b = panels["public"]
        y = labels(task)[a:b] > 0
        for m, f in FOLDERS.items():
            s = np.load(f / "Z" / (task + ".npy"))
            r = rankdata(s) / len(s)
            for i, j in events(y):
                rows.append(
                    dict(
                        domain=task,
                        model=m,
                        start=i + a,
                        end=j + a,
                        length=j - i,
                        onset=r[i : min(j, i + 32)].mean(),
                        whole=r[i:j].mean(),
                        tail=r[max(i, j - 32) : j].mean(),
                        peak=r[i:j].max(),
                    )
                )
    f = pd.DataFrame(rows)
    save("events", f)
    other = f[~((f.domain == "SWAT") & (f.start == 722828))]
    save(
        "event_mean",
        other.groupby(["domain", "model"])
        .agg(
            n=("start", "size"),
            onset=("onset", "mean"),
            whole=("whole", "mean"),
            tail=("tail", "mean"),
            peak=("peak", "mean"),
        )
        .reset_index(),
    )
    metrics = pd.read_csv(OUT / "metrics.csv").set_index(["model", "domain"])
    units = pd.read_csv(OUT / "units.csv")
    smd = units[units.domain == "SMD"].set_index("file")
    assert len(smd) == 28
    save(
        "smd_without",
        smd.drop("machine-3-7").mean(numeric_only=True).rename("AP").reset_index(),
    )
    save(
        "delta_metrics",
        pd.concat(
            [
                (metrics.loc[a] - metrics.loc[b]).assign(contrast=a + "-" + b)
                for a, b in PAIRS
            ]
        ).reset_index(),
    )


def costs():
    rows = []
    for m in MODES:
        jobs = ["channels"]
        if m in "RBC":
            jobs += ["Z", "mechanism", "holdout"] + [f"lane{i}/done" for i in range(4)]
        for job in jobs:
            meta = read(ROOT / m / (job + ".json"))
            rows.append(
                dict(
                    mode=m,
                    job="channels+ramp" if job == "channels" else job,
                    seconds=meta["seconds"],
                    peak_bytes=meta["peak_bytes"],
                )
            )
    save("cost", rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    from ..conditional_response.campaign import wait

    for arm in "RBC":
        for lane in range(4):
            wait(ROOT / arm / f"lane{lane}/done.json")
    start = time.monotonic()
    seal()
    replay()
    public(folders=FOLDERS, pairs=PAIRS, save=save, reuse=("P", "TF"))
    detail()
    costs()
    write(OUT / "report.json", dict(seconds_including_replay=time.monotonic() - start))
