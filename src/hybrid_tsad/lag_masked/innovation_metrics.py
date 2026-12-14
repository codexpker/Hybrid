"""Join labels only after the corresponding immutable score files exist."""

from concurrent.futures import ProcessPoolExecutor
import sys
import time
import numpy as np
import pandas as pd
from .fusion_evaluate import read, assess, labels, SK, RAW
from .fusion_normal import OLD, OUT as PREV
from .guided_metrics import compare, mechanism, levels, READS
from .weak_readout import STRATA, GRID
from .innovation_train import OUT
from .data import digest, write

COLUMNS = ["official", "abs", "A2"]
RESULTS = OUT / "tables"


def one_weak(pair):
    root, k = pair
    tables = mechanism(pair)
    lag, sig = STRATA[k]
    cell = root.name[:-4] if root.name.endswith("2025") else root.name[:-1]
    base = dict(arm=cell, lag=lag, noise=sig)
    with np.load(root / f"{k}.npz") as z:
        for row in tables[4]:
            j = row["bank"]
            i = READS.index(row["read"])
            s = levels(z[f"timing{j}"], z[f"receiver{j}"], i)[row["level"]]
            cut = z["threshold"][int(row["level"] == "system"), i]
            row.update(
                cut=cut,
                pass_exceed=(s[:2] > cut).mean(),
                break_exceed=(s[2:] > cut).mean(),
            )
    extra = []
    own = []
    if (root / "grid.json").exists():
        with np.load(root / f"grid{k}.npz") as f:
            for j, (mult, length) in enumerate(GRID):
                for i, readout in enumerate(COLUMNS):
                    v = np.concatenate((f["normal"][None], f["scores"][j]))
                    for who, s in levels(v, f["receiver"], i).items():
                        cut = f["threshold"][int(who == "system"), i]
                        extra.append(
                            dict(
                                **base,
                                mult=mult,
                                length=length,
                                level=who,
                                read=readout,
                                **compare(s[0], s[1:], cut),
                            )
                        )
        with np.load(root / f"trace{k}_0.npz") as f:
            y = f["residual"] + f["prediction"]
            for name in ("zero", "prior", "own", "prediction"):
                h = y * 0 if name == "zero" else f[name]
                d = f["order"][:, 0]
                r = f["order"][:, 4]
                ix = np.arange(len(d))
                driver = y[ix, :, d, :-lag]
                visible = np.repeat(f["mask"], 16, axis=-1)
                ok = (visible[:, r, lag:] != visible[:, d, :-lag]).transpose(1, 0, 2)
                pred = h[ix, :, r, lag:]
                own.append(
                    dict(
                        **base,
                        path=name,
                        rmse=np.mean((y - h) ** 2) ** 0.5,
                        visible=np.mean(((y[ix, :, r, lag:] - pred)[ok]) ** 2) ** 0.5,
                        slope=np.cov(driver[ok], pred[ok], ddof=0)[0, 1]
                        / np.var(driver[ok]),
                    )
                )
    return [*tables, extra, own]


def synthetic():
    roots = [OUT / "mechanism" / (c + "2025") for c in "ABCD"]
    assert all((r / "grid.json").exists() for r in roots)
    roots += [
        OLD / "mechanism" / c
        for c in ("oracle0", "regression0", "B12025", "frozen2025")
    ]
    with ProcessPoolExecutor(8) as pool:
        tables = list(pool.map(one_weak, [(r, k) for r in roots for k in range(6)]))
    for key, table in zip(
        ["prediction", "weak", "location", "calibration", "timing", "grid", "paths"],
        zip(*tables),
    ):
        frame = pd.DataFrame([row for block in table for row in block])
        if "read" in frame:
            frame = frame[frame.read.isin(COLUMNS)]
        frame.to_csv(RESULTS / (key + ".csv"), index=False)
        print(key, len(frame), flush=True)


def unit(path):
    r = read(path)
    bank = path.with_suffix(".npz")
    tag, stage = r["cell"], r["stage"]
    assert digest(bank) == r["sha"]
    task = path.stem
    sk = task.startswith("sk_")
    if sk:
        segment = pd.read_csv(SK / "segments.csv").iloc[int(task[3:])]
        assert (
            segment.file == r["input"]
            and segment.start + 191 == r["start"]
            and segment.stop == r["stop"]
        )
        if not segment.ranked:
            return [], []
        file = segment.file
        truth = pd.read_csv(RAW / file, sep=";").anomaly.values
        domain = "SKAB"
    else:
        file = task
        domain = "SMD" if task.startswith("machine") else task
        truth = labels(task)
    scores = np.load(bank)["scores"]
    assert len(scores) == r["stop"] - r["start"]
    rows = []
    ev = []
    for panel, (a, b) in r["panels"].items():
        if not sk:
            assert read(OLD / "banks" / "C" / "2025" / "Z" / (task + ".json"))[
                "panels"
            ][panel] == [a, b]
        key = dict(
            task=task,
            file=file,
            domain=domain,
            panel=panel,
            stage=stage,
            permission="source",
        )
        x = scores[a - r["start"] : b - r["start"]]
        met, e, *_ = assess(
            truth[a:b], a, dict(zip(COLUMNS, x.T)), dict(zip(COLUMNS, r["cut"])), key
        )
        for line in met + e:
            line["read"] = line.pop("method")
            line["method"] = tag
        rows += met
        ev += e
    return rows, ev


def recut(table, task, stage, panel):
    from .fusion_evaluate import bank, reference, archived

    ref = reference(task, False, stage)
    if task.startswith("sk_"):
        seg = pd.read_csv(SK / "segments.csv").iloc[int(task[3:])]
        a, b = int(seg.start) + 191, int(seg.stop)
        gt = pd.read_csv(RAW / seg.file, sep=";").anomaly.to_numpy()[a:b]
        values = dict(np.load(PREV / "sk" / (task[3:] + ".npz")))
    else:
        a, b = read(OLD / "banks" / "C" / "2025" / "Z" / (task + ".json"))["panels"][
            panel
        ]
        gt = labels(task)[a:b]
        values = (
            bank(task, stage, panel, a, b)
            if stage == "Z"
            else {"C": archived(task, stage, panel, a, b)}
        )
    assert len(ref["ends"]) == 510
    for method in table.method.unique():
        cut = np.sort(ref[method])[int(np.ceil(0.95 * 511)) - 1]
        hits = values[method] > cut
        sel = table.method == method
        if "cut" in table:
            table.loc[sel, ["cut", "fpr", "tpr"]] = [
                cut,
                hits[gt == 0].mean(),
                hits[gt > 0].mean(),
            ]
        else:
            table.loc[sel, "hit"] = [
                hits[int(r.start) - a : int(r.end) - a].mean()
                for r in table[sel].itertuples()
            ]
    return table


def collect():
    paths = sorted((OUT / "banks").glob("*/*/*.json"))
    assert len(paths) == 4 * (30 + 37) + 2, len(paths)
    with ProcessPoolExecutor(8) as pool:
        result = list(pool.map(unit, paths))
    for name, t in zip(("metrics", "events"), zip(*result)):
        a = pd.DataFrame([v for sub in t for v in sub])
        old = pd.read_csv(PREV / "tables" / (name + ".csv.gz"))
        old = old[
            (old.permission == "source") & ((old.stage == "Z") | (old.task == "PSM"))
        ]
        old = old[
            old.method.isin(["C", "B1", "B1_a2", "C_a2", "OLS", "OLS_a2"])
            & ((old.stage == "Z") | old.method.eq("C"))
        ]
        old = pd.concat(
            [
                recut(t.copy(), *pair)
                for pair, t in old.groupby(["task", "stage", "panel"])
            ]
        )
        keep = []
        for method, tag, style in [
            ("C", "original", "official"),
            ("B1", "B1", "official"),
            ("B1_a2", "B1", "A2"),
            ("C_a2", "original", "A2"),
            ("OLS", "OLS", "abs"),
            ("OLS_a2", "OLS", "A2"),
        ]:
            s = old[(old.method == method) & ((old.stage == "Z") | (tag == "original"))]
            assert len(s) > 0, method
            keep.append(s.assign(method=tag, read=style))
        frame = pd.concat([a, *keep], ignore_index=True)
        frame.to_csv(RESULTS / (name + ".csv.gz"), index=False)
        print(name, len(frame), flush=True)
    pd.DataFrame([dict(task=p.stem, **read(p)) for p in paths]).to_csv(
        RESULTS / "banks.csv", index=False
    )


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    job = sys.argv[1]
    if job == "synthetic":
        synthetic()
    elif job == "real":
        collect()
    else:
        raise ValueError(job)
    write(RESULTS / (job + ".json"), dict(seconds=time.perf_counter() - start))
