"""Historical public and isolated axes. Scores fixed before any label import/use."""

import ctypes, subprocess
import multiprocessing as mp
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from .plan import ROOT, SRC, SEEDS, p, real, read, MAIN
from .common import (
    start,
    finish,
    kernel,
    save,
    combine,
    thresholds,
    columns,
    ci,
    average_files,
)
from .model import VAR, FULL
from ..tf_frozen_1220.alarms import alarm
from ..tf_sender.events import contributions

MET = "AP ROC_AUC fpr5 tpr_at source_fpr source_tpr parent_fpr parent_tpr VUS_PR VUS_ROC".split()
OTHER = "early mid late recovery_fpr parent_recovery without onset_tpr onset_event event_hit threshold parent_threshold".split()
ALL = MET + OTHER


def prepare(tag="actual"):
    global FLIP
    kernel(tag)
    so = ROOT / (tag + "_flip.so")
    subprocess.run(
        ["g++", "-O3", "-fPIC", "-shared", str(SRC / "pairs.cpp"), "-o", str(so)],
        check=True,
    )
    FLIP = ctypes.CDLL(str(so)).flips
    FLIP.argtypes = (
        [ctypes.c_int] + [ctypes.c_void_p] * 3 + [ctypes.c_double, ctypes.c_void_p]
    )
    FLIP.restype = None
    a = np.array([1.0, 3.0, 2.0, 1.0, 3.0, 4.0, 1.0])
    b = np.array([4.0, 2.0, 2.0, 1.0, 3.0, 1.0, 2.0])
    y = np.arange(len(a)) % 2 == 0
    x = flip(y, a, b, 1.0)
    d = a[y, None] - a[~y]
    e = b[y, None] - b[~y]
    assert (
        x["fixed"] == ((d < 0) & (e > 0)).mean()
        and x["new"] == ((d > 0) & (e < 0)).mean()
    )


def flip(y, b, s, limit):
    v = np.zeros(7)
    d = [
        np.ascontiguousarray(a, dtype=t) for a, t in zip([y, b, s], ["uint8", "d", "d"])
    ]
    FLIP(len(y), *[x.ctypes.data for x in d], limit, v.ctypes.data)
    assert v[0] == y.sum() * (~y).sum()
    return dict(
        pairs=int(v[0]),
        **dict(
            zip(
                ["wrong", "locked_wrong", "new", "ties", "locked_right", "fixed"],
                v[1:] / v[0],
            )
        ),
    )


def axis(job):
    mode, t, subset = job
    d = real.domain(t)
    file, lo, y, _, _ = real.data(2025, mode, t, ["Z0"])
    if y.max() == y.min():
        return [], [], [], {}
    first = real.axis(2025, "public")[t]["lo"]
    take = slice(lo - first, lo - first + len(y))
    z = np.load(ROOT / "axis" / (t + ".npz"))
    w = z["w"][take]
    scores = z["scores"][:, take]
    events = real.events(y)
    keep = np.ones_like(y)
    i, j = max(events, key=lambda a: a[1] - a[0])
    keep[i:j] = False
    rows = []
    phases = []
    margins = []
    boots = {}
    counts = real.counts((len(y) + 1023) // 1024, 91219101)
    cuts = {k: thresholds(k) for k in SEEDS}
    for seed, name, ix, col in subset:
        k = SEEDS[ix]
        s = (w[:, col] if col < 12 else scores[ix, :, col - 12]).astype("d")
        assert len(s) == len(y) and np.isfinite(s).all()
        parent = name.split(".")[0] + ".Old" if col >= 12 else "Old"
        th = cuts[k][name]
        old = cuts[k][parent]
        a = alarm(y, s, th)
        b = alarm(y, s, old)
        key = dict(panel=mode, domain=d, file=file, record=t, seed=seed, model=name)
        if d in ["PSM", "SWAT"] and seed != "2025" and not name.startswith("g"):
            x = real.blocks(y, s, [th, old, old])[:, :8]
            v = real.volume(y, s, counts)
            mat = np.column_stack([x, v])
            boots[seed, name] = mat
        else:
            mat = np.column_stack([real.volume(y, s, counts[:1])])
        pr, roc = mat[0, -2:]
        values = dict(
            AP=average_precision_score(y, s),
            ROC_AUC=roc_auc_score(y, s),
            VUS_PR=pr,
            VUS_ROC=roc,
            **real.rates(s[~y], s[y], th),
            parent_fpr=b["fpr"],
            parent_tpr=b["tpr"],
        )
        if mat.shape[1] > 2:
            np.testing.assert_allclose(
                mat[0], [values[n] for n in MET], atol=1e-10, rtol=0
            )
        parts = contributions(y, s)
        hit = s > th
        current = []
        for i, j in events:
            u = min(i + 32, j)
            v = min(i + 192, j)
            end = j
            while end < min(j + 192, len(y)) and not y[end]:
                end += 1
            current.append(
                dict(
                    **key,
                    start=lo + i,
                    stop=lo + j,
                    n=j - i,
                    early=parts[i:u].sum(),
                    mid=parts[u:v].sum(),
                    late=parts[v:j].sum(),
                    on_hit=hit[i:u].mean(),
                    on_event=hit[i:u].any(),
                    event=hit[i:j].any(),
                    recovery_n=end - j,
                    recovery_fpr=hit[j:end].mean() if end > j else np.nan,
                    parent_recovery=(s[j:end] > old).mean() if end > j else np.nan,
                )
            )
        stage = {n: sum(x[n] for x in current) for n in ["early", "mid", "late"]}
        assert abs(sum(stage.values()) - values["AP"]) < 1e-10
        phases.extend(current)
        rows.append(
            dict(
                **key,
                **values,
                **stage,
                points=len(y),
                events=len(events),
                without=average_precision_score(y[keep], s[keep])
                if y[keep].any()
                else np.nan,
                recovery_fpr=a["recovery_fpr"],
                parent_recovery=b["recovery_fpr"],
                onset_tpr=a["onset_tpr"],
                onset_event=a["onset_event"],
                event_hit=a["event_hit"],
                threshold=th,
                parent_threshold=old,
            )
        )
        if col >= 12 and not name.endswith("off"):
            arm = name.split(".")[0]
            g = read(ROOT / f"cal{k}.json")["gamma"][int(arm == "F")]
            base = scores[ix, :, FULL.index(arm + ".off")].astype(float)
            ref = scores[ix, :, FULL.index(parent)].astype(float)
            limit = abs(g) * (1 + np.tanh(0.25))
            diff = abs(w[:, VAR.index(name.split(".")[1])] - w[:, 0])
            q = np.quantile(diff, [0.5, 0.95, 0.99])
            margins.append(
                dict(
                    **key,
                    gamma=g,
                    bound=limit,
                    **flip(y, base, s, limit),
                    **{"absW" + n: v for n, v in zip(("50", "95", "99"), q)},
                    gamma95=q[1] * abs(g),
                    change95=np.quantile(abs(s - ref), 0.95),
                )
            )
    return rows, phases, margins, boots


def run():
    rec = start("actual")
    prepare()
    jobs = []
    tasks = list(columns())
    for mode in ["public", "query"]:
        for t in real.axis(2025, mode):
            if t in ["SWAT", "PSM"]:
                jobs.extend((mode, t, [x]) for x in tasks)
            else:
                jobs.append((mode, t, tasks))
    jobs.sort(key=lambda j: 0 if j[1] == "SWAT" else 1)
    rows = []
    ev = []
    margins = []
    boot = {}
    with mp.get_context("fork").Pool(26) as pool:
        for j, (x, y, z, v) in enumerate(pool.imap_unordered(axis, jobs)):
            rows.extend(x)
            ev.extend(y)
            margins.extend(z)
            if v:
                boot.setdefault((x[0]["panel"], x[0]["domain"]), {}).update(v)
            if j % 20 == 0:
                print(j, flush=True)
    keys = ["panel", "domain", "model"]
    df = save("real_records", pd.DataFrame(rows).sort_values(keys + ["seed", "record"]))
    assert (
        df.query("panel=='public' and model=='Z0.Old' and seed=='2025'").events.sum()
        == 462
    )
    save("events", pd.DataFrame(ev).sort_values(keys + ["seed", "record", "start"]))
    ratios = [
        "wrong",
        "locked_wrong",
        "new",
        "ties",
        "locked_right",
        "fixed",
        "absW50",
        "absW95",
        "absW99",
        "gamma95",
        "change95",
    ]
    m = save(
        "fault_pairs", pd.DataFrame(margins).sort_values(keys + ["seed", "record"])
    )
    ms = (
        m.groupby(keys + ["seed", "file"], as_index=False)[ratios]
        .mean()
        .groupby(keys + ["seed"], as_index=False)[ratios]
        .mean()
    )
    save("fault_margin", combine(ms, keys, ratios))
    unit = df.groupby(keys + ["seed", "file"], as_index=False)[ALL].mean()
    unit = save("real_files", combine(unit, keys + ["file"], ALL))
    total = save("real", unit.groupby(keys + ["seed"], as_index=False)[ALL].mean())
    old = pd.read_csv(p.OUT / "overall.csv", float_precision="round_trip")
    for name, parent in [("F.Old", p.F), ("Z0.Old", "Z0")]:
        cols = ["panel", "domain", "seed"]
        now = total[total.model == name].set_index(cols).sort_index()
        then = old[old.model == parent].set_index(cols).sort_index()
        np.testing.assert_allclose(
            now[MET[:6] + MET[-2:]], then[MET[:6] + MET[-2:]], atol=1e-10, rtol=0
        )
    effects = []
    diffs = []
    for (mode, d), a in unit.groupby(["panel", "domain"]):
        x = a[a.seed.isin([MAIN, "shared"])]
        if d in ("PSM", "SWAT"):
            u = boot[mode, d]
            mat = {
                n: np.mean([v for (k, m), v in u.items() if m == n], 0)
                for n in VAR + FULL
            }
            ci(mat, MET, dict(panel=mode, domain=d), effects)
        else:
            bag = {
                f: {r.model: r[ALL].to_numpy(float) for _, r in g.iterrows()}
                for f, g in x.groupby("file")
            }
            ci(
                average_files(bag, d, sorted(bag)),
                ALL,
                dict(panel=mode, domain=d),
                effects,
            )
        for f, g in x.groupby("file"):
            g = g.set_index("model")
            for arm in ("Z0", "F"):
                for variant in VAR + ["off"]:
                    key = arm + "." + variant
                    diffs.append(
                        dict(
                            panel=mode,
                            domain=d,
                            file=f,
                            model=key,
                            **(g.loc[key, ALL] - g.loc[arm + ".Old", ALL]).to_dict(),
                        )
                    )
    save("real_interval", effects)
    save("file_delta", diffs)
    finish(rec)


if __name__ == "__main__":
    run()
