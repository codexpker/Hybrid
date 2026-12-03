"""Independent CPU evaluator. Only sealed score banks enter the label-side analysis."""

import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from .peer_state import OUT
from .train import ROOT
from .revision_metrics import measure
from .measure import labels


@lru_cache(4)
def coverage(task):
    inp = ROOT / "inputs" / task
    cfg = json.loads((inp / "identity.json").read_text())
    with np.load(inp / "plan.npz") as z:
        scheduled = np.unique(z["u"])
    u = scheduled[::72]
    assert len(u) >= 4
    data = np.load(inp / "numeric.npy", mmap_mode="r")

    def describe(ends):
        h = data[ends[:, None] - cfg["origin"] + np.arange(-71, -7)]
        return np.concatenate((h.mean(1), np.log(0.01 + h.std(1))), axis=-1)

    ref = describe(u[::2])
    med = np.median(ref, axis=0)
    scale = np.maximum(1.4826 * np.median(abs(ref - med), axis=0), 0.1)

    def distance(ends):
        return cdist(describe(ends) / scale, ref / scale).min(1) / np.sqrt(ref.shape[1])

    threshold = np.quantile(distance(u[1::2]), 0.95)
    lo, hi = cfg["panels"]["query"]
    idx = np.arange(lo, hi, 72)
    return idx - lo, distance(idx) <= threshold, threshold


def ranks(ref, s):
    return (np.searchsorted(ref, s, "left") + np.searchsorted(ref, s, "right")) / (
        2 * len(ref)
    )


def evaluate(path):
    measure(path)
    if (path.parent / "attribution.csv").exists():
        return
    meta = json.loads(path.read_text())
    task, seed = meta["task"], meta["seed"]
    p = (
        ROOT.parent
        / "normal_evidence"
        / "banks"
        / task
        / f"normal_{seed}_source"
        / "scores.npz"
    )
    with np.load(p) as z:
        old = z["Z_query"]
    a, b = meta["input"]["panels"]["query"]
    lab = labels(task).astype(int)
    cum = np.r_[0, lab.cumsum()]
    ix = np.arange(a, b)
    clean = cum[ix + 1] == cum[ix - 71]
    event = lab[a:b] > 0
    assert len(old) == len(ix) and clean.any()
    rows = []
    study, in_fit, cut = coverage(task)
    with np.load(path.parent / "scores.npz") as z:
        for key in z.files:
            if not key.endswith("_query"):
                continue
            s = z[key]
            r = ranks(np.sort(s[clean]), s)
            r0 = ranks(np.sort(old[clean]), old)
            for mask_name, m in (
                ("clean footprint", clean),
                ("endpoint event", event),
                ("old event in footprint", ~event & ~clean),
            ):
                for label, subset in (
                    ("all", np.flatnonzero(m)),
                    ("inside", study[in_fit & m[study]]),
                    ("outside", study[(~in_fit) & m[study]]),
                ):
                    if not len(subset):
                        continue
                    delta = s[subset] - old[subset]
                    diff = r[subset] - r0[subset]
                    rows.append(
                        dict(
                            task=task,
                            variant=meta["variant"],
                            seed=seed,
                            name=key[:-6],
                            group=mask_name,
                            coverage=label,
                            n=len(subset),
                            distance_cut=cut,
                            mean_delta=delta.mean(),
                            median_delta=np.median(delta),
                            score_p95=np.quantile(s[subset], 0.95),
                            score_p99=np.quantile(s[subset], 0.99),
                            rank_delta=diff.mean(),
                            rank_down=(diff < 0).mean(),
                        )
                    )
    pd.DataFrame(rows).to_csv(path.parent / "attribution.csv", index=False)


def main():
    total = 342
    with ProcessPoolExecutor(max_workers=8) as pool:
        while True:
            paths = sorted((OUT / "banks").glob("*/*/receipt.json"))
            todo = [p for p in paths if not (p.parent / "attribution.csv").exists()]
            list(pool.map(evaluate, todo))
            if len(paths) == total:
                break
            time.sleep(8)
    for name, dest in (
        ("metrics", "entity"),
        ("normal", "normal_windows"),
        ("attribution", "attribution"),
    ):
        frames = []
        for p in paths:
            src = p.parent / (name + ".csv")
            if not src.exists():
                continue
            t = pd.read_csv(src)
            if name == "normal":
                j = json.loads(p.read_text())
                t = t.assign(task=j["task"], seed=j["seed"], variant=j["variant"])
                g = t.groupby(["task", "seed", "variant", "mode"])
                t = pd.concat(
                    [
                        g.windows.sum(),
                        (
                            t.drop(columns="windows")
                            .select_dtypes("number")
                            .drop(columns="seed")
                            .mul(t.windows, axis=0)
                            .groupby(
                                [t[k] for k in ["task", "seed", "variant", "mode"]]
                            )
                            .sum()
                            .div(g.windows.sum(), axis=0)
                        ),
                    ],
                    axis=1,
                ).reset_index()
            frames.append(t)
        pd.concat(frames, ignore_index=True).to_csv(OUT / (dest + ".csv"), index=False)
    info = [json.loads(p.read_text()) for p in paths]
    pd.DataFrame([{k: v for k, v in j.items() if k != "input"} for j in info]).to_csv(
        OUT / "identities.csv", index=False
    )
    curve = []
    for p in (OUT / "models").glob("*/receipt.json"):
        j = json.loads(p.read_text())
        for c in j["curve"]:
            for i, domain in enumerate(("TEP", "HAI")):
                curve.append(
                    dict(
                        arm=j["arm"],
                        seed=j["seed"],
                        domain=domain,
                        step=c["step"],
                        fit=c["fit"][i],
                        select=c["select"][i],
                        level_mse=c["level_mse"][i],
                        response_mse=c["centered_mse"][i],
                        selected=j["selected"],
                        params=j["params"],
                        plan=j["plan"],
                        parent=j["parent"],
                        selected_sha=j["sha256"],
                        seconds=j["seconds"],
                    )
                )
    pd.DataFrame(curve).to_csv(OUT / "source_learning.csv", index=False)


if __name__ == "__main__":
    main()
