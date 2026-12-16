"""Single synthetic seed. All four model states and all directions share each draw."""

from collections import defaultdict
from pathlib import Path
import os
import numpy as np
import pandas as pd

from ..guided_metrics import levels, compare
from ..weak_readout import STRATA
from ..correspondence_paired import bootstrap
from .design import ROOT, IR, TABLES, Cell, GS, SWAP, info, digest, put
from .contrasts import ORDER, effects, split

ARCHIVE = Path(os.environ.get("ATTR_DOC", IR)) / "generic_structure"
NAMES = ("TimeBase", "Time", "SynBase", "FrFT")
COLS = ("auc", "ap", "fpr", "tpr", "net", "tpr5", "gap")
INDEX = ["task", "direction", "read", "level"]


def mechanism_paths(name):
    folder = (ROOT if name == "TimeBase" else GS) / "mechanism"
    bank = (SWAP / "mechanism" if name == "SynBase" else folder) / (name + "2025")
    pos = folder / "positive" / name
    return bank, pos


def response(data):
    v = data["prediction"].sum(0, dtype=float)
    n, sx, xx, sy, xy, _, err = v[:7]
    t = data["attention"].sum(0)
    return dict(
        visible=n / (n + v[7]),
        visible_rmse=np.sqrt(err / n),
        missing_rmse=np.sqrt(v[13] / v[7]),
        slope=(xy - sx * sy / n) / (xx - sx * sx / n),
        legal=t[0] / (len(data["attention"]) * 5),
        edge_hit=t[1] / t[0],
        sender_hit=t[2] / t[0],
        lag_hit=t[3] / t[0],
    )


def main():
    archived = {r["source"]: r for r in info(ARCHIVE / "mechanism_banks.json")}
    rng = np.random.default_rng(409831)
    weights = {}
    stats = []
    observations = []
    values = defaultdict(list)
    origins = []
    templates = {}
    rows = []
    for (rep, obj), name in zip(ORDER, NAMES, strict=True):
        cell = Cell("syn", rep, 2025, obj)
        ck = digest(cell.endpoint)
        bank, pos = mechanism_paths(name)
        meta = info(pos / "done.json")
        score = info(bank / "done.json")
        assert (
            score["model"] == meta["model"] == ck
            and digest(bank / "calibration.pt") == meta["fit"]
        )
        if name != "TimeBase":
            assert (
                meta["model"] == archived[name]["model"]
                and meta["banks"] == archived[name]["banks"]
            )
        for k, (lag, noise) in enumerate(STRATA):
            left = bank / f"{k}.npz"
            right = pos / f"{k}.npz"
            assert meta["banks"][k] == {
                "stratum": k,
                "bank": digest(left),
                "positive": digest(right),
            }
            ids = dict(
                representation=rep, objective=obj, seed=2025, lag=lag, noise=noise
            )
            origins.append(
                dict(
                    **ids,
                    model=ck,
                    base=left.as_posix(),
                    sha256=digest(left),
                    strong=right.as_posix(),
                    positive_sha=digest(right),
                    cal_sha=meta["fit"],
                    reused=name != "TimeBase",
                    bank_seconds=score["seconds"],
                    positive_seconds=meta["seconds"],
                )
            )
            with np.load(left) as data, np.load(right) as stronger:
                stats.append(dict(**ids, **response(data)))
                for tag in ("confirm", "strong", "timing0", "timing1", "timing2"):
                    delay = tag.startswith("timing")
                    arr = data["confirm" if tag == "strong" else tag]
                    if tag == "strong":
                        arr = arr[:, :96].copy()
                        arr[1:, :, [0, 1, 5], :] = stronger["scores"]
                    r = (
                        data["receiver" + tag[-1]]
                        if delay
                        else data["confirm_order"][: arr.shape[1], 4]
                    )
                    if name == "TimeBase":
                        templates[k, tag] = r.copy()
                    np.testing.assert_array_equal(r, templates[k, tag])
                    n = len(r)
                    assert n == (1024 if tag == "confirm" else 96)
                    # Positive control is the first 96 weak backgrounds. Do not
                    # pool tasks for a significance claim. Timing layers share IDs.
                    ident = tag if delay else (tag, k)
                    if ident not in weights:
                        weights[ident] = (
                            np.vstack(
                                [np.ones(n), rng.multinomial(n, [1 / n] * n, 1000)]
                            )
                            / n
                        )
                    task = (
                        "timing"
                        if delay
                        else ("weak" if tag == "confirm" else "strong")
                    )
                    for rule, j in [("official", 0), ("A2", 5)]:
                        for level, z in levels(arr, r, j).items():
                            cut = data["threshold"][int(level == "system"), j]
                            gap = (
                                (z[2] + z[3] - z[0] - z[1]).mean() if delay else np.nan
                            )
                            for direction, (cells, n0) in split(z).items():
                                key = task, direction, rule, level
                                m = compare(cells[:n0].ravel(), cells[n0:], cut)
                                rec = dict(
                                    **ids,
                                    **dict(zip(INDEX, key)),
                                    bank=tag,
                                    n_background=n,
                                    cut=cut,
                                    **m,
                                    interaction4=gap if direction == "both" else np.nan,
                                )
                                observations.append(rec)
                                values[rep, obj, key].append(
                                    bootstrap(cells, n0, weights[ident])
                                )
    df = pd.DataFrame(observations)
    targets = df.groupby(["representation", "objective", *INDEX])[
        [*COLS, "interaction4"]
    ].mean()
    deltas = []
    for key in sorted({k for r, o, k in values}):
        data = {}
        draws = {}
        for rep, obj in ORDER:
            metrics = targets.loc[rep, obj, *key]
            data[rep, obj] = metrics[list(COLS)].to_numpy()
            draws[rep, obj] = np.mean(values[rep, obj, key], axis=0)
            v = draws[rep, obj]
            np.testing.assert_allclose(v[0], metrics.auc, atol=1e-10)
            lo, hi = np.quantile(v[1:], [0.025, 0.975])
            rows.append(
                dict(
                    representation=rep,
                    objective=obj,
                    seed=2025,
                    **dict(zip(INDEX, key)),
                    strata=len(values[rep, obj, key]),
                    **metrics.to_dict(),
                    auc_lo=lo,
                    auc_hi=hi,
                )
            )
        diffs = effects(draws)
        for label, vector in effects(data).items():
            lo, hi = np.quantile(diffs[label][1:], [0.025, 0.975])
            np.testing.assert_allclose(diffs[label][0], vector[0], atol=1e-10)
            deltas.append(
                dict(
                    comparison=label,
                    seed=2025,
                    **dict(zip(INDEX, key)),
                    **dict(zip(COLS, vector)),
                    auc_lo=lo,
                    auc_hi=hi,
                )
            )
    # Check all old official and A2 pooled metrics and both timing orientations.
    old = pd.read_csv(ARCHIVE / "synthetic_main.csv").set_index(
        ["model", "task", "read", "level"]
    )
    for (rep, obj), name in zip(ORDER, NAMES, strict=True):
        if name == "TimeBase":
            continue
        for task in ("timing", "weak", "strong"):
            for rule in ("official", "A2"):
                for level in ("system", "local"):
                    ref = old.loc[name, task, rule, level]
                    row = targets.loc[rep, obj, task, "both", rule, level]
                    np.testing.assert_allclose(
                        ref[list(COLS[:-1])],
                        row[list(COLS[:-1])],
                        rtol=1e-12,
                        atol=1e-12,
                    )
                    # Historical gap is an FP32 difference saved via pandas'
                    # shortest round-tripping decimal. Compare in that dtype.
                    assert np.float32(ref["gap"]) == np.float32(row["gap"])
                    if task == "timing":
                        for d, key in [("EL-EE", "early"), ("LE-LL", "late")]:
                            np.testing.assert_allclose(
                                ref[key],
                                targets.loc[rep, obj, task, d, rule, level].auc,
                                atol=1e-9,
                            )
    for file, body in (
        ("mechanisms", rows),
        ("mechanism_effects", deltas),
        ("synthetic_banks", origins),
        ("mechanism_strata", observations),
        ("response", stats),
    ):
        put(TABLES / (file + ".csv"), body)
    print(
        "Synthetic replay complete",
        len(observations),
        "strata",
        len(rows),
        "points",
        len(deltas),
        "effects",
        flush=True,
    )


if __name__ == "__main__":
    main()
