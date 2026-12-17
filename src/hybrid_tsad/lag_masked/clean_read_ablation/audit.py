"""Export only aggregate evidence and identities from authorized storage."""

from collections import defaultdict
import json
import sys
import pandas as pd
import numpy as np
import torch
from ..time_generic_attribution.banks import get, jobs
from ..time_generic_attribution.real import subset_metrics, labels
from ..time_visibility.ledger import named, summarize, auc_draws
from ..visibility_generic.controls import weights
from ..data import Target, digest
from .run import Entry, predict
from .training import base, meta
from .design import ROOT, ARM, SEEDS, ARMS, PAIRS, POLICY, FLOW

OUT = ROOT / "evidence"


def emit(name, rows):
    pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False, lineterminator="\n")


def evidence():
    rows = defaultdict(list)
    for s in SEEDS:
        c = Entry(s, ARM)
        dst = c.endpoint.parent
        doc = base.info(dst / "done.json")
        expected, first = meta(s, False)
        assert all(doc[k] == v for k, v in expected.items())
        assert doc["curve"] == digest(dst / "curve.jsonl") and doc["stream"] == FLOW
        key = digest(c.endpoint)
        assert key == doc["checkpoint"]
        ck = torch.load(c.endpoint, map_location="cpu", weights_only=True)
        assert all(a["step"].item() == 2000 for a in ck["optimizer"]["state"].values())
        assert len(ck["optimizer"]["param_groups"]) == 1
        assert (
            sum(v["exp_avg"].numel() for v in ck["optimizer"]["state"].values()) == 8345
        )
        rows["training"].append(doc)
        for item in base.info(dst / "checks.json"):
            rows["preservation"].append(dict(seed=s, **item))
        for line in (dst / "curve.jsonl").read_text().splitlines():
            rec = json.loads(line)
            for z in rec.pop("aux"):
                rows["curves"].append(dict(seed=s, **rec, **z))
        target = Target("PSM")
        lo = target.panels["public"][0]
        x = target.get(np.arange(lo, lo + 4), device="cpu").numpy()
        val = predict(c.endpoint, key, x)
        b = c.banks / "PSM.npz"
        i = lo - base.info(b.with_suffix(".json"))["start"]
        truth = np.load(b)["values"][i : i + 4]
        np.testing.assert_allclose(val, truth, atol=2e-5, rtol=2e-5)
        rows["reload"].append(
            dict(
                arm=ARM,
                seed=s,
                checkpoint=key,
                path=str(c.endpoint),
                cpu_error=abs(val - truth).max(),
            )
        )
        rows["holdout_blocks"].extend(
            pd.read_csv(
                c.work / "paired_holdout.csv", float_precision="round_trip"
            ).to_dict("records")
        )
    for k, v in rows.items():
        emit(k, v)
    p = ROOT / "smoke"
    check = base.info(p / "reloaded.json")
    done = base.info(p / "done.json")
    assert check["ok"] and check["checkpoint"] == done["checkpoint"] == digest(
        p / "final.pt"
    )
    fast = base.info(p / "fast.json")
    emit(
        "smoke",
        [
            dict(
                **done,
                **row,
                relative=fast["relative"],
                gradient=fast["grad"],
                reload_error=max(check["errors"]),
            )
            for row in fast["domains"]
        ],
    )


def controls():
    w = weights()
    rows, banks, intervals = [], [], []
    draws = defaultdict(list)
    for seed in SEEDS:
        for arm in ARMS:
            c = Entry(seed, arm)
            mode = str(int(c.full))
            for k in range(6):
                path = (c.work if arm == ARM else c.controlled) / f"{k}.npz"
                if arm == ARM:
                    item = base.info(path.with_suffix(".json"))
                    assert digest(path) == item["sha"]
                    banks.append(dict(seed=seed, path=str(path), arm=arm, **item))
                else:
                    item = pd.read_csv(c.controlled / "complete.csv").iloc[k].to_dict()
                    assert digest(path) == item["sha256"]
                assert digest(c.endpoint) == item["model"]
                old = Entry(seed, POLICY).controlled / path.name
                with np.load(path) as a, np.load(old) as b:
                    for name in ["time0", "time1", "time2", "weak"]:
                        np.testing.assert_array_equal(
                            a[name + "_order"], b[name + "_order"]
                        )
                        v = a[name + mode]
                        np.testing.assert_array_equal(v[..., 0], b[name + "1"][..., 0])
                        timing = name != "weak"
                        task = "timing" if timing else "weak"
                        bank = int(name[-1]) if timing else 0
                        for level, col in [("local", 5), ("system", 8)]:
                            series = v[..., col].mean(-1)
                            for direction, z in named(series, task).items():
                                if arm == ARM:
                                    rows.append(
                                        dict(
                                            kind="real",
                                            seed=seed,
                                            arm=arm,
                                            lag=item["lag"],
                                            noise=item["noise"],
                                            bank=bank,
                                            level=level,
                                            task=task,
                                            direction=direction,
                                            **summarize(z, timing),
                                        )
                                    )
                                if level == "system" and (
                                    timing or direction == "both"
                                ):
                                    draws[arm, task, direction].append(
                                        auc_draws(z, w[task, bank if timing else k])
                                    )
    for task, direction in sorted(set(z[1:] for z in draws)):
        m = {a: np.mean(draws[a, task, direction], axis=0) for a in ARMS}
        for a, b in PAIRS:
            diff = m[a] - m[b]
            lo, hi = np.quantile(diff[1:], [0.025, 0.975])
            intervals.append(
                dict(
                    task=task,
                    direction=direction,
                    comparison=a + "-" + b,
                    auc=diff[0],
                    lo=lo,
                    hi=hi,
                )
            )
    emit("controls", rows)
    emit("controlled_banks", banks)
    emit("background_intervals", intervals)


def catch_slice():
    task = "SWAT"
    ref = next(r for t, r, _ in jobs() if t == task)
    start, stop = 495611, 943512
    assert list(ref["panels"]["public"]) == [start, 944856]
    y = labels(task)[start:stop].astype(int)
    rows = []
    for s in SEEDS:
        for a in ARMS:
            v, logs = get(Entry(s, a), task, ref, True)
            x = v["public"][: len(y), 0]
            metrics = subset_metrics(np.arange(len(y)), x, y, 0, len(y))
            rows.append(
                dict(
                    task=task,
                    seed=s,
                    arm=a,
                    start=start,
                    stop=stop,
                    positives=int(y.sum()),
                    **{k: metrics[k] for k in ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC"]},
                )
            )
    emit("catch_swat", rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    for job in sys.argv[1:]:
        {"select": evidence, "controls": controls, "catch": catch_slice}[job]()
        print(job, flush=True)
