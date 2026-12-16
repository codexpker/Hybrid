"""Post-seal checks, event accounting and paired resampling. No model selection."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from time import monotonic
import sys
import json
import numpy as np
import pandas as pd
import torch
from ..balanced_interaction.evaluate import panel_eval, labels, hold, info, digest
from ..time_visibility.ledger import named, summarize
from ..data import Target
from .run import SEEDS, PAIRS, PLAN, ROOT, case, Parent, predict, members, ARMS

DEST = ROOT / "release"


def save(name, x):
    pd.DataFrame(x).to_csv(DEST / (name + ".csv"), index=False, lineterminator="\n")


def history():
    out = defaultdict(list)
    save("zero", info(ROOT / "zero.json"))
    for seed in SEEDS:
        for arm in ("Z", *ARMS):
            c = case(seed, arm)
            z = PLAN["z"][str(seed)]
            path = c.endpoint
            ck = info(path.with_name("done.json"))
            sha = ck["checkpoint"]
            assert sha == digest(path)
            ids = dict(seed=seed, role=arm)
            out["normal"].append(dict(role=arm, **hold(c)))
            if arm != "Z":
                assert (
                    ck["parent"] == z["checkpoint"]
                    and ck["stream"] == z["stream"]
                    and ck["plan"] == z["plan"]
                )
                assert ck["weight"] == float(z["weight"]) and ck["target_plan"] == PLAN[
                    "targets"
                ].get(arm)
                assert ck["curve"] == digest(path.with_name("curve.jsonl"))
                out["training"].append(ck)
                for rec in info(path.with_name("checks.json")):
                    out["preservation"].append({**ids, **rec})
                for line in path.with_name("curve.jsonl").read_text().splitlines():
                    a = json.loads(line)
                    out["curve"].append(
                        {**ids, **a, "N": (a["source0"] + a["source1"]) / 2}
                    )
            task = "machine-1-1" if arm == "SMD" else "PSM"
            target = Target(task)
            start = target.panels["query"][0]
            x = target.get(np.arange(start, start + 4), device="cpu").numpy()
            v = predict(path, sha, x)
            bank = c.banks / (task + ".npz")
            a = start - info(bank.with_suffix(".json"))["start"]
            ref = np.load(bank)["values"][a : a + 4]
            np.testing.assert_allclose(v, ref, atol=2e-5, rtol=2e-5)
            out["reload"].append(
                {
                    **ids,
                    "path": str(path),
                    "checkpoint": sha,
                    "task": task,
                    "max_abs": abs(v - ref).max(),
                }
            )
    for k, v in out.items():
        save(k, v)


def evaluate(task):
    start = monotonic()
    domain = "PSM" if task == "PSM" else "SMD"
    cells = [case(s, domain if a == "U" else a) for s in SEEDS for a in "ZSU"]
    x = Target(task)
    lo, hi = x.panels["query"]
    raw = {}
    out = defaultdict(list)
    for c in cells:
        path = c.banks / (task + ".npz")
        row = info(path.with_suffix(".json"))
        assert (
            row["sha"] == digest(path)
            and row["input"] == x.identity["numeric"]
            and row["task"] == task
        )
        assert row["model"] == digest(c.endpoint) and row["panels"]["query"] == [lo, hi]
        assert row["start"] <= lo and row["stop"] >= hi
        i = lo - row["start"]
        a = np.load(path)["values"][i : i + hi - lo]
        raw[c] = dict(query=a)
        if c.arm == "Z":
            z = a
        err = abs(z[:, [1, 3]] - a[:, [1, 3]])
        np.testing.assert_allclose(z[:, [1, 3]], a[:, [1, 3]], rtol=2e-5, atol=2e-5)
        out["scores"].append(
            dict(
                seed=c.seed,
                arm=c.arm,
                role=c.role,
                task=task,
                path=str(path),
                lo=lo,
                hi=hi,
                own_abs_error=err[:, 0].max(),
                own_mse_error=err[:, 1].max(),
                **{
                    k: v
                    for k, v in row.items()
                    if k not in ("fields", "panels", "task")
                },
            )
        )
    curves = panel_eval(
        task, task, "query", raw, labels(task) > 0, lo, hi, out, cells, PAIRS
    )
    assert curves.shape == (2001, 3, 3)
    print(task, monotonic() - start, flush=True)
    return out, curves


def summarize_ap(bydom):
    rows = []
    for domain, items in bydom.items():
        assert len(items) == (1 if domain == "PSM" else 28)
        a = np.stack([x for x, _ in items])
        sparse = sum(int(b) for _, b in items)
        avg = a.mean(0)
        stats = {arm: avg[:, :, j] for j, arm in enumerate("ZSU")}
        stats.update({x + "-" + y: stats[x] - stats[y] for x, y in PAIRS})
        for stat, draws in stats.items():
            for seed, vec in zip(
                [*SEEDS, "mean"], [*draws.T, draws.mean(1)], strict=True
            ):
                low, high = np.quantile(vec[1:], [0.025, 0.975])
                rows.append(
                    dict(
                        domain=domain,
                        statistic=stat,
                        seed=seed,
                        AP=vec[0],
                        lo=low,
                        hi=high,
                        files=len(items),
                        fixed=sparse,
                    )
                )
    save("ap_intervals", rows)


def controlled():
    records = []
    banks = []
    for seed in SEEDS:
        folder = Parent(seed, "DN-Read").controlled
        base = pd.read_csv(folder / "complete.csv")
        for k in range(6):
            row = base[base.k == k].iloc[0]
            with np.load(folder / f"{k}.npz") as old:
                for role in ("Z", *ARMS):
                    c = case(seed, role)
                    path = (folder if role == "Z" else c.work) / f"{k}.npz"
                    z = (
                        info(path.with_suffix(".json"))
                        if role != "Z"
                        else dict(sha=row.sha256, model=row.model, seconds=row.open_s)
                    )
                    assert z["model"] == digest(c.endpoint) and z["sha"] == digest(path)
                    ids = dict(seed=seed, role=role, lag=row.lag, noise=row.noise)
                    banks.append({**ids, "path": str(path), **z})
                    with np.load(path) as data:
                        for name in ("time0", "time1", "time2", "weak"):
                            np.testing.assert_array_equal(
                                data[name + "_order"], old[name + "_order"]
                            )
                            a = data[name + "1"]
                            np.testing.assert_array_equal(
                                a[..., 0], old[name + "1"][..., 0]
                            )
                            timing = name != "weak"
                            task = "timing" if timing else "weak"
                            for level, col in [("local", 5), ("system", 8)]:
                                for direction, s in named(
                                    a[..., col].mean(-1), task
                                ).items():
                                    records.append(
                                        dict(
                                            **ids,
                                            task=task,
                                            bank=name,
                                            direction=direction,
                                            level=level,
                                            n=a.shape[1],
                                            **summarize(s, timing),
                                        )
                                    )
    save("controlled_banks", banks)
    save("control_cells", records)


if __name__ == "__main__":
    torch.set_num_threads(1)
    DEST.mkdir(exist_ok=True)
    assert len(list((ROOT / "train").glob("*/*/done.json"))) == 9
    if sys.argv[1] == "collect":
        history()
        controlled()
    else:
        out = defaultdict(list)
        bydom = defaultdict(list)
        with ProcessPoolExecutor(int(sys.argv[1])) as pool:
            for data, arr in pool.map(evaluate, members("PSM") + members("SMD")):
                b = data["blocks"][0]
                bydom[b["domain"]].append((arr, b["sparse"]))
                for k, v in data.items():
                    out[k].extend(v)
        for k, v in out.items():
            save(k, v)
        summarize_ap(bydom)
