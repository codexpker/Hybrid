"""Score the pre-sealed independent record IDs at their final endpoint."""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .local_evidence import LAGS, local_inputs
from .local_evidence_source import OUT, load_head, network
from .native_v_conditioning import sha
from .timeradar_history_paper import read
from .trajectory_evaluation import save_rows
from .trajectory_experiment import dump
from .unified_lag_edge_cached import history_slopes
from .unified_lag_probe import generate


@torch.no_grad()
def run(w):
    tic = time.monotonic()
    out = w / OUT
    net, parent = network(w, "full")
    head, cfg = load_head(w, "full")
    rows = []
    for c, lag, seed in read(out / "probe_plan.json"):
        variants = generate(c, seed, lag)
        seq = torch.tensor(np.stack(list(variants.values())), device="cuda", dtype=torch.float32)
        h = seq[:, :-100]
        x = seq[:, -100:]
        feats = local_inputs(seq, history_slopes(net, h[:1]).expand(len(seq), -1), cfg["floors"])
        loc, p, n = head.embed(feats, c)
        loc = head.output(loc).squeeze(-1) - head.output.bias * (1 - feats[-1])
        attr, recv, send, _ = feats
        selected = (
            (attr[0, :, 1] == 1)
            & (attr[0, :, 3 + LAGS.index(lag)] == 1)
            & (send[0] < c // 2)
            & (recv[0] == send[0] + c // 2)
        )
        own = (attr[0, :, 0] == 1) & (recv[0] == 0)
        level = (attr[0, :, 2] == 1) & (recv[0] == 0)
        for i, case in enumerate(variants):
            v = net(h[i : i + 1], x[i : i + 1], history_start=0, current_start=512)[1][0]
            b = torch.log1p(v / cfg["aV"])
            rows.append(
                dict(
                    width=c,
                    lag=lag,
                    seed=seed,
                    case=case,
                    V=float(v),
                    S=float(b + head.delta(p[i], cfg["cap"])),
                    no_cross=float(b + head.delta(n[i], cfg["cap"])),
                    known_edges=int(selected.sum()),
                    possible_edges=c // 2,
                    known_cross=float(loc[i, selected].mean()) if selected.any() else np.nan,
                    self0=float(loc[i, own].mean()),
                    level0=float(loc[i, level].mean()),
                )
            )
    summary = []
    for c in (25, 31):
        for lag in LAGS:
            for a, ref in (
                ("cross_shift", "clean"),
                ("cross_shift", "common_shift"),
                ("cross_shift", "energy_common"),
                ("self_alternation", "clean"),
                ("self_alternation", "energy_smooth"),
                ("weak_pulse", "clean"),
                ("weak_pulse", "weak_common"),
            ):
                for metric in ("S", "V", "no_cross", "known_cross", "self0", "level0"):

                    def values(case):
                        return np.array(
                            [
                                r[metric]
                                for r in rows
                                if (r["width"], r["lag"], r["case"]) == (c, lag, case)
                            ]
                        )

                    pos, neg = values(a), values(ref)
                    ok = np.isfinite(pos) & np.isfinite(neg)
                    pos, neg = pos[ok], neg[ok]
                    summary.append(
                        dict(
                            width=c,
                            lag=lag,
                            case=a,
                            reference=ref,
                            readout=metric,
                            n=len(pos),
                            AUC=(
                                roc_auc_score(
                                    np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]
                                )
                                if len(pos)
                                else np.nan
                            ),
                            mean_difference=(pos - neg).mean() if len(pos) else np.nan,
                            wins=int((pos > neg).sum()),
                        )
                    )
    save_rows(out / "probe_points.csv", rows)
    save_rows(out / "probe_summary.csv", summary)
    dump(
        out / "probe_receipt.json",
        dict(
            parent=parent,
            head=sha(out / "full.pt"),
            plan=sha(out / "probe_plan.json"),
            seconds=time.monotonic() - tic,
            peak_bytes=torch.cuda.max_memory_allocated(),
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(Path(sys.argv[1]).resolve())
