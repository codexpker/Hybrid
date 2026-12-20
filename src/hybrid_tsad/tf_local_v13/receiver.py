"""Receiver identities are used only in the post-seal simulator diagnostics."""

import numpy as np

from ..lag_masked.time_visibility.ledger import named
from ..tf_pool.mechanisms import bootstrap
from .effects import estimates
from .plan import ROOT, SEEDS, STATES, F, T, read
from .real import MEAN, save


def evaluate(bank):
    cols = read(ROOT / "scores/2025/controlled/done.json")["local"]
    rows = []
    dist = {}
    summary = []
    alarms = []
    for k in SEEDS:
        data = bank.DATA[k]

        def record(key, task, cells, x, subset=None, s=-1, j=-1):
            y = data["local_" + key] if subset is None else data["local_" + key][subset]
            for i, cell in enumerate(cells):
                vals = y[i].astype(float)
                summary.append(
                    dict(
                        seed=k,
                        task=task,
                        stratum=s,
                        bank=j,
                        cell=cell,
                        n=len(vals),
                        **dict(zip(cols, vals.mean(0))),
                    )
                )
            return y

        def evaluate_pair(task, kind, x, y, w, s=-1, j=-1, sign=0):
            a = {"proto": y[..., cols.index("proto")]}
            for m in STATES:
                if m.startswith("Aligned"):
                    a[m + ".local"] = y[..., cols.index(m + ".local")]
                    a[m + ".lift"] = y[..., cols.index(m + ".lift")]
                    a[m + ".without"] = x[..., bank.COLS.index(m)] - a[m + ".lift"]
            a["system"] = x[..., bank.COLS.index(T)]
            a["F"] = x[..., bank.COLS.index(F)]
            for m, z in a.items():
                pairs = (
                    named(z, kind)
                    if kind in ("timing", "weak")
                    else {str(sign): (z[0], z[1])}
                )
                for dr, p in pairs.items():
                    if dr not in ("both", "hEL", "hLE") and kind in ("timing", "weak"):
                        continue
                    est = bootstrap(p, w, np.inf)[:, :4]
                    group = k, task, dr, m
                    dist[group] = dist.get(group, 0) + est / (
                        6 if kind == "weak" else 18 if kind == "timing" else 1
                    )
                    rows.append(
                        dict(
                            seed=k,
                            task=task,
                            direction=dr,
                            source=m,
                            stratum=s,
                            bank=j,
                            **dict(zip(bank.FIELDS[:4], est[0])),
                        )
                    )

        for s in range(6):
            for prefix in bank.BANKS:
                key = f"{prefix}_{s}"
                x = data[key]
                y = record(
                    key,
                    prefix,
                    ["normal", "+8", "-8", "+6", "-6", "+12", "-12"][: len(x)],
                    x,
                    s=s,
                )
                for j, n in enumerate([8] if len(x) == 3 else [8, 6, 12]):
                    ix = [0, 1 + 2 * j, 2 + 2 * j]
                    evaluate_pair(
                        prefix + str(n), "weak", x[ix], y[ix], bank.W[x.shape[1]][s], s
                    )
                    for m in bank.ALL:
                        cut = bank.cutoffs(k, m)[0]
                        hits = x[ix, :, bank.COLS.index(m)].astype(float) > cut
                        alarms.append(
                            dict(
                                seed=k,
                                task=prefix + str(n),
                                model=m,
                                stratum=s,
                                n=x.shape[1],
                                false=int(hits[0].sum()),
                                positive=int(hits[1].sum()),
                                negative=int(hits[2].sum()),
                            )
                        )
            for j in range(3):
                for label in ("old", "new", "fresh", "v12", "v13"):
                    key = f"t_{label}_{s}_{j}"
                    x = data[key]
                    y = record(
                        key, "timing_" + label, ["EE", "LL", "EL", "LE"], x, s=s, j=j
                    )
                    evaluate_pair("timing_" + label, "timing", x, y, bank.M[j], s, j)
        for (task, cell, sign), ix in bank.INDEX.items():
            record("ctrl", task, [cell + str(sign)], None, np.asarray(ix)[None])
        for task, a, b in [
            ("ramp", "D", "J"),
            ("ramp", "R", "J"),
            ("shift", "R", "J"),
            ("step", "legal_step", "normal"),
        ]:
            for sign in [0] if task == "step" else [-1, 1]:
                ix = np.array([bank.INDEX[task, c, sign] for c in [b, a]])
                evaluate_pair(
                    task + "." + a + "-" + b,
                    "control",
                    data["ctrl"][ix],
                    data["local_ctrl"][ix],
                    bank.U,
                    sign=sign,
                )
    out = []
    for task, d, m in sorted({key[1:] for key in dist}):
        for k in (*SEEDS, MEAN):

            def draws(name):
                return (
                    dist[k, task, d, name]
                    if k != MEAN
                    else (dist[2026, task, d, name] + dist[2027, task, d, name]) / 2
                )

            v = draws(m)
            for metric, i in [("auc", 0), ("tpr_at", 3)]:
                out.append(
                    dict(
                        seed=k,
                        task=task,
                        direction=d,
                        source=m,
                        metric=metric,
                        **estimates(v[:, i]),
                        **{
                            "vs_system_" + f: t
                            for f, t in estimates(
                                v[:, i] - draws("system")[:, i]
                            ).items()
                        },
                    )
                )
    save("receiver_interval", out)
    save("receiver_strata", rows)
    save("receiver_mass", summary)
    save("weak_counts", alarms)
