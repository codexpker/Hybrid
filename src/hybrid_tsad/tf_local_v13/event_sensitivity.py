"""Post-seal sensitivity to the most influential single event. No changes to scores."""

from pathlib import Path
import time
import pandas as pd
import numpy as np
from sklearn.metrics import average_precision_score
from .plan import ROOT, OUT, read, write, digest, F, V, C, T, R
from .real import data, gate


def run():
    start = time.time()
    index = read(OUT / "index.json")
    stamp = gate()
    assert stamp == index["seal"]
    for f in ["events.csv.gz", "segment.csv.gz"]:
        assert digest(OUT / f) == index["files"][f]
    events = pd.read_csv(OUT / "events.csv.gz", float_precision="round_trip")
    seg = pd.read_csv(OUT / "segment.csv.gz", float_precision="round_trip")
    idx = ["domain", "file", "task", "start", "end"]
    e = (
        events[(events.panel == "public") & events.seed.isin([2026, 2027])]
        .pivot_table(index=idx, columns="model", values="ap")
        .reset_index()
    )
    rows = []
    for domain, p in e.groupby("domain"):
        for target, ref in [(V, F), (T, F), (T, C), (T, V), (T, R)]:
            diff = p[target] - p[ref]
            for rule, ix in [("max_gain", diff.idxmax()), ("max_loss", diff.idxmin())]:
                r = p.loc[ix]
                for k in (2026, 2027):
                    u = seg[
                        (seg.panel == "public")
                        & (seg.seed == k)
                        & (seg.domain == domain)
                    ].pivot(index=["file", "task"], columns="model", values="AP")[
                        [target, ref]
                    ]

                    def total():
                        return u.groupby(level="file").mean().dropna()

                    before = total()
                    _, lo, y, _, scores = data(k, "public", r.task, [target, ref])
                    keep = np.ones(len(y), dtype=bool)
                    keep[int(r.start) - lo : int(r.end) - lo] = False
                    assert y[~keep].all() and (~keep).sum() == r.end - r.start
                    for j, name in enumerate([target, ref]):
                        np.testing.assert_allclose(
                            average_precision_score(y, scores[:, j]),
                            u.loc[(r.file, r.task), name],
                            atol=1e-10,
                            rtol=0,
                        )
                        u.loc[(r.file, r.task), name] = (
                            average_precision_score(y[keep], scores[keep, j])
                            if y[keep].any()
                            else np.nan
                        )
                    after = total()
                    rows.append(
                        dict(
                            domain=domain,
                            seed=k,
                            target=target,
                            ref=ref,
                            rule=rule,
                            file=r.file,
                            task=r.task,
                            start=int(r.start),
                            end=int(r.end),
                            event_delta=diff.loc[ix],
                            before=(before[target] - before[ref]).mean(),
                            after=(after[target] - after[ref]).mean(),
                            files_before=len(before),
                            files_after=len(after),
                        )
                    )
    dst = ROOT / "event_sensitivity.csv"
    pd.DataFrame(rows).to_csv(dst, index=False, float_format="%.17g")
    write(
        ROOT / "event_sensitivity.json",
        dict(
            seal=stamp,
            sha=digest(dst),
            script=digest(Path(__file__)),
            start=start,
            seconds=time.time() - start,
        ),
    )


if __name__ == "__main__":
    run()
