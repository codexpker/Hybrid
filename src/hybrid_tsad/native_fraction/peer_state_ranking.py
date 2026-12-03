"""Post-seal paired rank attribution. Hidden event labels never enter a model or update."""

import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .peer_state import OUT
from .peer_state_collect import coverage, ranks
from .measure import labels


def analyze(p):
    meta = json.loads(p.read_text())
    task = meta["task"]
    seed = meta["seed"]
    init = meta["init"]
    start, stop = meta["input"]["panels"]["query"]
    lab = labels(task).astype(int)
    cum = np.r_[0, lab.cumsum()]
    ends = np.arange(start, stop)
    footprint_clean = cum[ends + 1] == cum[ends - 71]
    event = lab[ends] > 0
    study, inside, _ = coverage(task)
    sp = p.parent.parent / f"summary_{seed}_{init}"
    assert json.loads((sp / "receipt.json").read_text())["input"] == meta["input"]
    archive = p.parent.parent / f"peer_{seed}_source" / "scores.npz"
    rows = []
    st = np.flatnonzero(np.diff(np.r_[False, event, False].astype(int)) == 1)
    en = np.flatnonzero(np.diff(np.r_[False, event, False].astype(int)) == -1)
    with (
        np.load(archive) as z,
        np.load(sp / "scores.npz") as ctl,
        np.load(p.parent / "scores.npz") as cand,
    ):
        for k in cand:
            if not k.endswith("_query"):
                continue
            val = cand[k]
            vr = ranks(np.sort(val[footprint_clean]), val)
            for label, ref in (
                ("matched summary", ctl[k]),
                ("own source Z", z["Z_query"]),
            ):
                if k == "Z_query" and label == "own source Z":
                    continue
                dr = vr - ranks(np.sort(ref[footprint_clean]), ref)
                for g, mask in (
                    ("event", event),
                    ("clean72", footprint_clean),
                    ("history overlap", ~footprint_clean & ~event),
                ):
                    for panel, ix in (
                        ("all", np.flatnonzero(mask)),
                        ("inside", study[mask[study] & inside]),
                        ("outside", study[mask[study] & ~inside]),
                    ):
                        if not len(ix):
                            continue
                        rows.append(
                            dict(
                                task=task,
                                seed=seed,
                                mode=k[:-6],
                                reference=label,
                                group=g,
                                coverage=panel,
                                points=len(ix),
                                score_delta=np.median(val[ix] - ref[ix]),
                                rank_delta=dr[ix].mean(),
                                rank_down=(dr[ix] < 0).mean(),
                                events=len(st) if g == "event" else 0,
                                equal_event_rank_delta=np.mean(
                                    [dr[a:b].mean() for a, b in zip(st, en)]
                                )
                                if g == "event" and panel == "all"
                                else np.nan,
                            )
                        )
    return pd.DataFrame(rows)


def main():
    paths = sorted((OUT / "banks").glob("*/peer_*/receipt.json"))
    assert len(paths) == 126
    manifest = []
    for receipt in sorted((OUT / "banks").glob("*/*/receipt.json")):
        j = json.loads(receipt.read_text())
        inp = j["input"]
        manifest.append(
            dict(
                task=j["task"],
                seed=j["seed"],
                init=j["init"],
                variant=j["variant"],
                plan=inp["plan"],
                numeric=inp["numeric"],
                parent=j["parent"],
                representation=j["representation"],
                displacements=j["states"],
                scores=j["bank"],
                eligible=inp["eligible"],
                public_start=inp["panels"]["public"][0],
                public_stop=inp["panels"]["public"][1],
                query_start=inp["panels"]["query"][0],
                query_stop=inp["panels"]["query"][1],
            )
        )
    pd.DataFrame(manifest).to_csv(OUT / "asset_manifest.csv", index=False)
    with ProcessPoolExecutor(max_workers=6) as pool:
        pd.concat(pool.map(analyze, paths)).to_csv(
            OUT / "paired_ranks.csv.gz", index=False
        )


if __name__ == "__main__":
    main()
