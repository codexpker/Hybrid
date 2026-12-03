"""Evaluate after training and attribute scheduled gradient exposures on the label side."""

import json
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .target_response import OUT
from .revision_metrics import measure
from .measure import labels
from .train import digest


def analyze(path):
    measure(path)
    cfg = json.loads(path.read_text())
    dst = path.parent
    if cfg["init"] != "source" or (dst / "attribution.csv").exists():
        return
    lab = np.asarray(labels(cfg["task"]))
    valid = np.isin(lab, [0, 1])
    prefix = np.r_[0, np.cumsum(np.where(valid, lab, 0), dtype=np.int64)]
    missing = np.r_[0, np.cumsum(~valid)]
    rows = []
    for version in ("legacy", "expanded"):
        with np.load(dst / (version + "_influence.npz")) as a:
            ends = a["ends"].ravel()
            legal = (ends >= 71) & (ends < len(lab))
            ix = np.clip(ends, 71, len(lab) - 1)
            known = legal & (missing[ix + 1] == missing[ix - 71])
            event = prefix[ix + 1] - prefix[ix - 71]
            cur = prefix[ix + 1] - prefix[ix - 7]
            loss, wt, gn, cos_step, cos_batch = [
                a[k].ravel()
                for k in ("loss", "weight", "norm", "cos_step", "cos_batch")
            ]
            vectors = a["grad"].reshape(len(ends), -1)
            masks = {
                "all": np.ones(len(ends), dtype=bool),
                "clean72": known & (event == 0),
                "current8_event": known & (cur > 0),
                "history_event_only": known & (event > 0) & (cur == 0),
                "unknown": ~known,
            }
            for label, sel in masks.items():
                for down in (False, True):
                    take = sel & (wt <= 0.5) if down else sel
                    n = take.sum()
                    row = dict(
                        version=version,
                        role=label,
                        scope="weight_le_half" if down else "all_weights",
                        exposures=n,
                        unique_ends=len(np.unique(ends[take])),
                        raw_mass=gn[take].sum(dtype=np.float64),
                        weighted_mass=(gn[take] * wt[take]).sum(dtype=np.float64),
                    )
                    if n:
                        row.update(
                            mean_loss=loss[take].mean(),
                            median_loss=np.median(loss[take]),
                            mean_weight=wt[take].mean(),
                            grad_median=np.median(gn[take]),
                            grad_p99=np.quantile(gn[take], 0.99),
                            grad_max=gn[take].max(),
                            cos_to_batch=cos_batch[take].mean(),
                            cos_to_step=cos_step[take].mean(),
                            weighted_net_norm=np.linalg.norm(
                                (vectors[take] * wt[take, None]).mean(0)
                            ),
                        )
                    rows.append(row)
    pd.DataFrame(rows).to_csv(dst / "attribution.csv", index=False)


def main():
    done = set()
    with ProcessPoolExecutor(8) as pool:
        while len(done) < 126:
            candidates = sorted(
                p
                for p in (OUT / "banks").glob("*/*/receipt.json")
                if p not in done and time.time() - p.stat().st_mtime > 1
            )
            if candidates:
                list(pool.map(analyze, candidates))
                done.update(candidates)
            else:
                time.sleep(3)
    out = {k: [] for k in ("entity", "influence", "normal", "cost")}
    for p in sorted(done):
        j = json.loads(p.read_text())
        assert digest(p.with_name("scores.npz")) == j["bank"]
        out["entity"].append(
            pd.read_csv(p.with_name("metrics.csv")).assign(init=j["init"])
        )
        out["cost"].append(
            pd.DataFrame(
                [
                    {
                        k: j[k]
                        for k in (
                            "task",
                            "seed",
                            "init",
                            "parent",
                            "bank",
                            "seconds",
                            "prepare_seconds",
                        )
                    }
                ]
            )
        )
        if j["init"] == "source":
            for k, name in (("influence", "attribution"), ("normal", "normal")):
                out[k].append(
                    pd.read_csv(p.with_name(name + ".csv")).assign(
                        task=j["task"], seed=j["seed"]
                    )
                )
    for k, t in out.items():
        pd.concat(t, ignore_index=True).to_csv(OUT / (k + ".csv"), index=False)


if __name__ == "__main__":
    main()
