"""Read held-out labels only after endpoint sealing. Keep public/common and suffix separate."""

import csv
import sys
import time
from pathlib import Path

import numpy as np

from .left_decoder_context_metrics import AUTHOR
from .left_smd_reliability_eval import ranked
from .local_evidence_source import EDGE, OUT
from .native_v_conditioning import sha
from .timeradar_history_paper import PAPER, SMD, read
from .timeradar_history_paper_metrics import truth
from .timeradar_history_smd import METRICS
from .trajectory_evaluation import load_author_metric, save_rows
from .trajectory_experiment import dump


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def run(w, d, order=False):
    tic = time.monotonic()
    root = w / OUT
    task = root / "targets" / d
    receipt = read(task / "full/receipt.json")
    archive = w / PAPER / "public_entity.csv"
    public = [r for r in rows(archive) if r["task"] == d and r["panel"] == "public_common"]
    assert public and len({(r["start"], r["stop"]) for r in public}) == 1
    panels = dict(
        public=(int(public[0]["start"]), int(public[0]["stop"])), query=tuple(receipt["query"])
    )
    metric = load_author_metric(w / AUTHOR)
    y = truth(w, d)
    result = []

    def add(panel, method, ix, values, identity):
        lo, hi = panels[panel]
        bound = (ix >= lo) & (ix < hi)
        np.testing.assert_array_equal(ix[bound], np.arange(lo, hi))
        result_metrics, err = ranked(y[lo:hi], values[bound], metric)
        result.append(
            dict(
                task=d,
                method=method,
                panel=panel,
                start=lo,
                stop=hi,
                positives=int(y[lo:hi].sum()),
                bank=identity,
                AP_ROC_error=err,
                **result_metrics
            )
        )

    if order:
        import torch

        scale = float(torch.load(root / "full.pt", weights_only=True, map_location="cpu")["aV"])
        with np.load(root / "variance" / d / "no_order.npz") as a, np.load(
            task / "full/Z.npz"
        ) as z, np.load(task / "full/V.npz") as v:
            np.testing.assert_array_equal(a["index"], z["index"])
            score = z["score"] - np.log1p(v["score"] / scale) + np.log1p(a["V"] / scale)
            add(
                "public",
                "no_history_order_Z",
                z["index"],
                score,
                sha(root / "variance" / d / "no_order.npz"),
            )
    else:
        for state in ("full", "initial"):
            path = task / state
            if not path.exists():
                assert state == "initial" and not receipt["support"]
                continue
            rr = read(path / "receipt.json")
            for mode, digest in rr["scores"].items():
                file = path / (mode + ".npz")
                assert digest == sha(file)
                with np.load(file) as a:
                    ix = a["index"]
                    np.testing.assert_array_equal(ix, a["available"])
                    for panel in (
                        ("public", "query")
                        if mode in ("Z", "V")
                        else ("public",) if mode == "no_cross" else ("query",)
                    ):
                        add(
                            panel,
                            mode if state == "full" else "no_project_F",
                            ix,
                            a["score"],
                            digest,
                        )

        def reuse(panel, name, r, identity):
            lo, hi = panels[panel]
            assert (int(r["start"]), int(r["stop"]), int(r["positives"])) == (
                lo,
                hi,
                int(y[lo:hi].sum()),
            )
            result.append(
                dict(
                    task=d,
                    method=name,
                    panel=panel,
                    start=lo,
                    stop=hi,
                    positives=int(y[lo:hi].sum()),
                    bank=identity,
                    AP_ROC_error=r.get(
                        "independent_AP_ROC_error",
                        r.get("max_AP_ROC_error", r.get("independent_AP_ROC_max_error", "")),
                    ),
                    **{k: r[k] for k in METRICS}
                )
            )

        for r in public:
            if r["method"] in ("history",) or (r["method"] == "native" and d in ("PSM", "SWAT")):
                continue
            label = (
                "native_Z"
                if r["method"] == "native"
                else r["method"] + ("_" + r["seed"] if r["method"] == "CATCH" else "")
            )
            reuse("public", label, r, r["bank_sha256"])
        if d in ("PSM", "SWAT"):
            for folder, prefix in (
                (EDGE, "edge"),
                (Path("results/unified_lag_dev_v1"), "original"),
            ):
                for r in rows(w / folder / "metrics.csv"):
                    if (
                        r["domain"] != d
                        or (r["arm"] == "native" and prefix == "original")
                        or r["arm"] == "initial"
                    ):
                        continue
                    reuse(
                        r["panel"],
                        ("native" if r["arm"] == "native" else prefix) + "_" + r["mode"],
                        r,
                        r["sha256"],
                    )
        else:
            manifest = {
                (r["arm"], r["stage"]): r
                for r in rows(w / SMD / "bank_manifest.csv")
                if r["entity"] == d
            }
            for r in rows(w / SMD / "metrics.csv"):
                if r["entity"] == d and r["arm"] == "native":
                    reuse(
                        "query",
                        "native_" + r["stage"],
                        r,
                        manifest["native", r["stage"]]["bank_sha256"],
                    )
            for r in rows(w / PAPER / "F_entity.csv"):
                if r["task"] == d and r["method"] == "native_F":
                    reuse("query", "native_F", r, r["bank_sha256"])
    save_rows(task / ("order_metrics.csv" if order else "metrics.csv"), result)
    dump(
        task / ("order_eval.json" if order else "eval.json"),
        dict(seconds=time.monotonic() - tic, rows=len(result)),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), sys.argv[2], "--order" in sys.argv)
