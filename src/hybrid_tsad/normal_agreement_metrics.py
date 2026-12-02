"""Evaluate sealed banks, preserving public/common and isolated target axes."""

import hashlib
import sys
import time
from pathlib import Path
import numpy as np
from .normal_agreement_target import OUT, read, sha, dump
from .local_evidence_metrics import ranked, truth, load_author_metric, AUTHOR, rows
from .normal_agreement_experiment import table


def run(w, d, state):
    tic = time.monotonic()
    path = w / OUT / "targets" / d / state
    spec = read(path / "train.json")
    old = rows(w / "results/local_evidence_v1/published/entity.csv")
    taskrows = [r for r in old if r["task"] == d]
    metric = load_author_metric(w / AUTHOR)
    labels = truth(w, d)
    parts = sorted(path.glob("bank_*.json"))
    receipts = [read(p) for p in parts]
    assert receipts and [r["part"] for r in receipts] == list(
        range(receipts[0]["parts"])
    )
    data = {}
    sources = []
    for p, r in zip(parts, receipts, strict=True):
        fp = p.with_suffix(".npz")
        assert (
            r["bank"] == sha(fp)
            and r["input"] == spec["input"]
            and r["parent"] == spec["parent"]
        )
        assert (
            r["weights"] == receipts[0]["weights"]
            and r["condition"] == receipts[0]["condition"]
        )
        sources.append(r["bank"])
        with np.load(fp) as a:
            for k in a.files:
                data.setdefault(k, []).append(a[k])
    data = {k: np.concatenate(v) for k, v in data.items()}
    ix = data.pop("index")
    qi = data.pop("query_index")
    np.testing.assert_array_equal(qi, np.arange(*spec["query"]))
    np.testing.assert_array_equal(
        ix, np.arange(*(spec["public"] if state == "full" else spec["query"]))
    )
    bank_id = hashlib.sha256("|".join(sources).encode("ascii")).hexdigest()
    variance_check = None
    if state == "full":
        previous = w / "results/local_evidence_v1/targets" / d / "full"
        archived = read(previous / "receipt.json")
        assert (
            archived["input_hash"] == spec["input"]
            and archived["parent"] == spec["parent"]
        )
        assert sha(previous / "V.npz") == archived["scores"]["V"]
        with np.load(previous / "V.npz") as native:
            np.testing.assert_array_equal(native["index"], ix)
            diff = np.abs(native["score"] - data["V"])
            variance_check = dict(
                archived=archived["scores"]["V"],
                mean=float(diff.mean()),
                maximum=float(diff.max()),
                relative_max=float((diff / (np.abs(native["score"]) + 1e-6)).max()),
            )
    results = []
    for k, v in data.items():
        common = k in ("Z", "V", "tf", "relation", "mismatch", "raw")
        for panel in (("public", "query") if common else ("query",)):
            r = next(
                row
                for row in taskrows
                if row["panel"] == panel and row["method"] == "Z"
            )
            lo, hi = int(r["start"]), int(r["stop"])
            assert int(r["positives"]) == labels[lo:hi].sum()
            ids = ix if common else qi
            use = (ids >= lo) & (ids < hi)
            np.testing.assert_array_equal(ids[use], np.arange(lo, hi))
            vals, err = ranked(labels[lo:hi], v[use], metric)
            results.append(
                dict(
                    task=d,
                    method=k if state == "full" else "no_project_F",
                    panel=panel,
                    start=lo,
                    stop=hi,
                    positives=int(r["positives"]),
                    bank=bank_id,
                    AP_ROC_error=err,
                    **vals
                )
            )
    table(path / "metrics.csv", results)
    dump(
        path / "eval.json",
        dict(
            seconds=time.monotonic() - tic,
            rows=len(results),
            ordered_shard_hashes=sources,
            bank_id=bank_id,
            variance_check=variance_check,
            readout_hashes=receipts[0]["weights"],
        ),
    )


if __name__ == "__main__":
    run(Path.cwd(), *sys.argv[1:])
