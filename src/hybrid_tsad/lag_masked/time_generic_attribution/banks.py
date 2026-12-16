"""Authenticate frozen parents, source cuts and window ranges independently of labels."""

from functools import lru_cache
from pathlib import Path
import os
import numpy as np
import pandas as pd
from .design import IR, OLD, ROOT, TABLES, digest, info, put, cells
from ..fusion_normal import SK

ARCHIVE = Path(os.environ.get("ATTR_DOC", IR))
QUERY = Path("results/lag_masked_time_adapt_v1")


def key(c):
    return dict(representation=c.rep, objective=c.objective, seed=c.seed)


def jobs():
    seg = pd.read_csv(SK / "segments.csv")
    add = [r for r in seg.itertuples() if r.scored]
    assert (
        len(seg),
        len(add),
        sum(bool(r.ranked) for r in add),
        seg[seg.ranked.gt(0)].file.nunique(),
    ) == (78, 37, 34, 33)
    truth = {}
    for r in add:
        truth[f"sk_{r.segment}"] = r
    paths = sorted((OLD / "banks/D/Z").glob("*.json"))
    assert len(paths) == 67
    return [(p.stem, info(p), truth.get(p.stem)) for p in paths]


@lru_cache(None)
def references():
    df = pd.read_csv(ARCHIVE / "generic_structure/banks.csv")
    rg = pd.read_csv(ARCHIVE / "correspondence/repeat/banks.csv")
    q = pd.read_csv(ARCHIVE / "time_adapt/banks.csv")
    rows = []
    for g in (
        df[(df.stage == "G") & df["mode"].isin(["Time", "FrFT"])],
        rg[rg.tag.eq("BaseS")],
        q[q.stage.eq("S")],
    ):
        rows.extend(list(g.itertuples()))
    return {(r.model, r.task, r.start, r.stop): r.sha for r in rows}


@lru_cache(None)
def endpoint(c):
    sha = digest(c.endpoint)
    assert sha == info(c.endpoint.with_name("done.json"))["checkpoint"]
    return sha


def paths(c, task):
    folder = c.work / "banks" / c.tag
    return sorted(folder.glob(task + "_?of6.json")) or [folder / (task + ".json")]


def sidecar(c, task):
    if c.rep == "Time" and (c.objective == "Generic" or getattr(c, "generic_parent", False)):
        return (
            QUERY
            / ("PSM" if task == "PSM" else "SMD")
            / str(c.seed)
            / "scores/S"
            / (task + ".json")
        )
    if c.rep == "FrFT" and c.objective == "Base" and c.seed == 2025 and task == "PSM":
        return OLD / "banks/D/S/PSM.json"
    return None


def get(c, task, ref, check=False):
    """Supply archived columns verbatim, retaining the distinct old PSM Base QUERY."""
    keys = key(c)
    sha = endpoint(c)
    parts = []
    logs = []
    last = None

    def extract(p, extra):
        meta = info(p)
        start, stop = meta["start"], meta["stop"]
        assert meta["input"] == ref["input"] and meta["model"] == sha
        file = p.with_suffix(".npz")
        if check:
            assert digest(file) == meta["sha"]
            if not c.new:
                assert meta["sha"] == references()[sha, task, start, stop]
        with np.load(file) as z:
            if "values" in z:
                data = z["values"].astype(float)
            else:
                assert extra and c.rep == "FrFT" and c.seed == 2025
                j = z["residual"].astype(float)
                o = j + (z["prediction"].astype(float) - z["own"])
                data = np.c_[z["scores"][:, 0], abs(o).mean(1), abs(j).mean(1)]
        assert len(data) == stop - start and np.isfinite(data).all()
        logs.append(
            dict(
                **keys,
                task=task,
                start=start,
                stop=stop,
                sha256=meta["sha"],
                model=sha,
                path=file.as_posix(),
                input=meta["input"],
                source=("new" if c.new else "query supplement" if extra else "archive"),
                columns=data.shape[1],
                seconds=meta.get("seconds", 0.0),
                error=meta.get("error", np.nan),
                peak_bytes=meta.get("peak", None),
            )
        )
        return data, meta

    for p in paths(c, task):
        data, r = extract(p, False)
        assert r["task"] == task
        assert r["panels"]["public"] == ref["panels"]["public"]
        if task == "PSM" or task.startswith("machine"):
            if "query" in r["panels"]:
                assert r["panels"]["query"] == ref["panels"]["query"]
            else:
                assert sidecar(c, task) is not None
        if last is None:
            origin = r["start"]
        else:
            assert last == r["start"]
        last = r["stop"]
        parts.append(data)
    raw = np.concatenate(parts)
    windows = {}
    for panel, (a, b) in ref["panels"].items():
        if panel == "query" and not (task == "PSM" or task.startswith("machine")):
            continue
        assert origin <= a < b <= last
        x = raw[a - origin : b - origin].copy()
        if panel == "query" and (p := sidecar(c, task)) is not None:
            y, meta = extract(p, True)
            assert meta["start"] == a and meta["stop"] == b
            np.testing.assert_allclose(x[:, :3], y[:, :3], atol=2e-5, rtol=2e-5)
            if c.rep == "Time":
                np.testing.assert_array_equal(x[:, :3], y[:, :3])
            x = y
        if x.shape[1] == 7:
            np.testing.assert_allclose(x[:, 5] + x[:, 6], x[:, 0], rtol=2e-5, atol=2e-5)
        windows[panel] = x
    return windows, logs


def hold(c):
    p = c.work / "holdout" / (c.tag + ".npz")
    meta = info(p.with_suffix(".json"))
    assert meta["sha"] == digest(p) and meta["model"] == endpoint(c)
    with np.load(p) as data:
        score = data["normal"][:, 0].astype(float)
        assert score.shape == (510,) and np.isfinite(score).all()
        cut = np.sort(score)[485]
        row = dict(
            **key(c),
            model=meta["model"],
            bank=p.as_posix(),
            sha=meta["sha"],
            n=len(score),
            threshold=cut,
            cal_FPR=(score > cut).mean(),
            seconds=meta["seconds"],
        )
        for d in ["TEP", "HAI"]:
            v = data[d + "_mse"]
            assert v.shape == (512,)
            row[d + "_risk"] = float(v.astype(float).mean())
            a = data[d] if c.new else data[d][0]
            assert a.size == 512
            row[d + "_avg"] = float(a.astype(float).mean())
        return row


def seal(new):
    ready = ROOT / ("new" if new else "archived")
    ready.mkdir(exist_ok=True)
    logs = []
    held = []
    for c in cells("real"):
        if new != c.new:
            continue
        held.append(hold(c))
        for task, ref, seg in jobs():
            windows, files = get(c, task, ref, True)
            logs.extend(files)
        print(c.name, len(logs), flush=True)
    put(ready / "scores.csv", logs)
    put(ready / "normal.csv", held)
    if new:
        for name in ["scores", "normal"]:
            out = pd.concat(
                [
                    pd.read_csv(
                        ROOT / x / (name + ".csv"), float_precision="round_trip"
                    )
                    for x in ["archived", "new"]
                ],
                ignore_index=True,
            )
            assert len(out) == (947 if name == "scores" else 12)
            if name == "scores":
                assert out.path.is_unique and out.sha256.is_unique
            out.to_csv(TABLES / (name + ".csv"), index=False)
        seg = pd.read_csv(SK / "segments.csv")
        seg["status"] = np.where(
            seg.ranked,
            "ranked",
            np.where(seg.scored, "single class", "shorter than window"),
        )
        seg.to_csv(TABLES / "segments.csv", index=False)


if __name__ == "__main__":
    import sys

    assert sys.argv[1] in ("new", "archive")
    seal(sys.argv[1] == "new")
