"""Create all numerical tables from the supplied full-precision exports."""

from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
data = root / "data"
dst = root / "tables"
dst.mkdir(exist_ok=True)


def read(k):
    return pd.read_csv(data / (k + ".csv"), float_precision="round_trip")


def row(df, **fields):
    for k, v in fields.items():
        df = df[df[k] == v]
    assert len(df) == 1, fields
    return df.iloc[0]


D = ["PSM", "SWAT", "SMD", "SKAB"]
A = ["G-M0", "G-O0", "DN-All", "Clean-Read", "DN-Read"]
N = {
    "G-M0": "Time-G",
    "G-O0": "Open",
    "SWAT": "SWaT",
    "Historical raw reader": "Raw reader",
    "Synchronous raw reader": "Sync. reader",
    "Anomaly Transformer": "Anomaly Tr.",
}
M = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC"]
metrics = M + ["tpr5", "fpr", "tpr"]
E = read("external")
C = read("chain")
T = read("main")
Q = read("target_main")
B = read("by_seed")
R = read("target_by_seed")
F = read("by_file")
L = read("mechanism")
intervals = pd.concat(
    [read("parent_ap_intervals"), read("ap_intervals")]
).drop_duplicates()
G = ["Time-G minus Own-G", "G-O0-G-M0", "DN-Read-DN-All", "DN-Read-Clean-Read"]


def fmt(x, n=4, sign=False):
    if isinstance(x, str):
        return N.get(x, x)
    if pd.isna(x):
        return "--"
    return "$" + format(x, ("+" if sign else "") + "." + str(n) + "f") + "$"


def emit(name, rows, n=4):
    lines = [
        line if isinstance(line, str) else " & ".join(fmt(x, n) for x in line) + r" \\"
        for line in rows
    ]
    (dst / (name + ".tex")).write_bytes(("\n".join(lines) + "\n").encode())


def contrast(k):
    for a in A:
        for b in A:
            if k == a + "-" + b:
                return N.get(a, a) + " vs. " + N.get(b, b)
    return k.replace(" minus ", " vs. ")


DOMAINS = ("PSM", "SWaT", "SMD")


def run_label(group):
    """Use the same domain order as the metric columns even for shuffled input."""
    counts = [row(group, domain=domain).runs for domain in DOMAINS]
    assert all(x > 0 and x == int(x) for x in counts), counts
    return str(counts[0]) if len(set(counts)) == 1 else "/".join(map(str, counts))


def collect():
    for ln in (data / "SHA256SUMS").read_text().splitlines():
        sha, k = ln.split("  ")
        assert sha == hashlib.sha256((data / k).read_bytes()).hexdigest(), k
    reg = read("external_registry").replace({"domain": {"SWAT": "SWaT"}})
    assert reg.source.str.startswith("docs/experiments/lag_masked/").all()
    for keys, df in reg.groupby(
        ["axis", "domain", "method", "setting", "initialization"]
    ):
        t = row(
            E,
            **dict(
                zip(["axis", "domain", "method", "setting", "initialization"], keys)
            ),
        )
        # A machine is an evaluation unit, never an extra training repetition.
        assert df[["seed", "task"]].notna().all().all(), keys
        assert not df.duplicated(["task", "seed"]).any(), keys
        assert df.task.nunique() == (28 if t.domain == "SMD" else 1), keys
        assert df.groupby("task").seed.nunique().eq(t.runs).all(), keys
        assert df.seed.nunique() == t.runs, keys
        np.testing.assert_allclose(
            df.groupby("seed")[M].mean().mean(), t[M].astype(float), atol=1e-10
        )
    for a in A:
        for dom in D:
            z = row(T, arm=a, domain=dom, panel="public")
            t = row(
                E,
                method="Time-G" if a == "G-M0" else a,
                domain=N.get(dom, dom),
                axis="Public",
            )
            np.testing.assert_allclose(
                z[M].astype(float), t[M].astype(float), atol=1e-10
            )
    for tab, raw in [(T, B), (Q, R)]:
        for _, z in tab.iterrows():
            y = raw[
                (raw.arm == z.arm) & (raw.domain == z.domain) & (raw.panel == z.panel)
            ]
            assert len(y) == 3
            np.testing.assert_allclose(
                y[metrics].mean(), z[metrics].astype(float), atol=1e-11
            )
            np.testing.assert_allclose(y.AP.std(), z.AP_std, atol=1e-11)
    original = read("arch_absolute").query("stage=='G'")
    for _, z in C.iterrows():
        for s in [2025, 2026, 2027]:

            def ap(k):
                if k in ["Own-G", "Time-G", "FrFT-G"]:
                    return row(original, domain=z.domain, mode=k[:-2], seed=s).AP
                return row(B, panel="public", domain=z.domain, seed=s, arm=k).AP

            pair = (
                z.comparison.split(" minus ")
                if " minus " in z.comparison
                else next((a, b) for a in A for b in A if a + "-" + b == z.comparison)
            )
            np.testing.assert_allclose(
                ap(pair[0]) - ap(pair[1]), z["AP_" + str(s)], atol=2e-12
            )
    for x in (read("u_paired"), read("target_paired")):
        for _, z in x.iterrows():
            a, b = z.comparison.split("-")
            np.testing.assert_allclose(
                row(Q, domain=z.domain, arm=a)[M].astype(float)
                - row(Q, domain=z.domain, arm=b)[M].astype(float),
                z[M].astype(float),
                atol=2e-12,
            )
    assert read("parent_parameters").query("read==True").n.sum() == 8345
    assert (
        read("parent_preservation").query("arm=='DN-Read'").own_score.abs().max() == 0
    )
    for ax in ["Public", "CATCH intersection"]:
        r = []
        for k, g in E.query("axis==@ax and domain!='SKAB'").groupby(
            ["method", "setting", "initialization"]
        ):
            method, setting, init = k
            access = {
                "Generic": "Source",
                "Full continuation": "Source",
                "Read continuation": "Source",
                "Z": "Source",
                "N": "Normal",
            }.get(setting, setting)
            time = (
                "Block"
                if method in ["Anomaly Transformer", "DADA", "TimeRCD", "LEFT", "CATCH"]
                else "End"
            )
            attrs = [
                method,
                access,
                {
                    "Source": "Multi",
                    "Deterministic": "Fit",
                    "Random": "New",
                    "Released": "Public",
                }[init],
                time,
                run_label(g),
            ]
            if method == "CATCH":
                assert attrs[-1] == "3/1/1", "Reconcile Table III and S2 with CATCH runs"
            if method == "DN-Read":
                assert attrs[-1] == "3", "Reconcile DN-Read run counts"
            vals = [x for dom in DOMAINS for x in row(g, domain=dom)[M]]
            r.append(attrs + vals)
        r.sort(
            key=lambda k: (
                {"Frozen": 0, "Normal": 1, "Source": 2}[k[1]],
                k[2],
                k[3],
                k[0] == "DN-Read",
                k[0],
            )
        )
        emit("all" if ax == "Public" else "catch", r)
        if ax == "Public":
            sub = []
            for header, rows in [
                ("Released weights", r[:0] + [z for z in r if z[1] == "Frozen"]),
                (
                    "Target normal training",
                    [
                        z
                        for z in r
                        if z[1] == "Normal" and z[0] != "Historical raw reader"
                    ],
                ),
                (
                    "Normal sources, frozen on target",
                    [
                        z
                        for z in r
                        if z[0] in ["MMA", "Time-G", "DN-Read"] and z[1] == "Source"
                    ],
                ),
            ]:
                sub += [
                    r"\midrule\multicolumn{16}{l}{\itshape "
                    + header
                    + r"}\\[-1pt]"
                ]
                for z in rows:
                    sub.append(
                        [r"\textbf{DN-Read}" if z[0] == "DN-Read" else z[0]] + z[2:]
                    )
            emit("public", sub)
    emit(
        "skab_summary",
        [[z.method, *z[M]] for _, z in E.query("domain=='SKAB'").iterrows()],
    )
    r = []
    for x in A:
        scores = L[L.arm == x]

        def val(task, level, direction="both"):
            return row(scores, level=level, task=task, direction=direction).auc

        r.append(
            [
                x,
                val("timing", "local"),
                *[
                    val("timing", "system", k)
                    for k in ["both", "gEL", "gLE", "hEL", "hLE"]
                ],
                val("weak", "local"),
                val("weak", "system"),
            ]
        )
    emit("mechanism", r)
    emit(
        "target",
        [
            [t, x, *row(Q, domain=t, arm=x)[metrics]]
            for t in ["PSM", "SMD"]
            for x in ["Z", "S", "U", "NREF"]
        ],
    )
    emit(
        "alarm",
        [
            [
                t,
                *row(T, domain=t, arm="DN-Read", panel="public")[
                    ["tpr5", "fpr", "tpr"]
                ],
            ]
            for t in D
        ],
    )
    emit(
        "holdout",
        [
            [
                s,
                k,
                *[
                    row(
                        read("holdout"), domain=s, input="disturbed", arm=x, group=k
                    ).mse
                    for x in A[-2:]
                ],
            ]
            for s in ["TEP", "HAI"]
            for k in ["selected", "other", "all"]
        ],
        5,
    )
    emit(
        "pairs",
        [
            [
                contrast(z.comparison),
                z.domain,
                *[fmt(z["AP_" + str(s)], 5, True) for s in range(2025, 2028)],
                fmt(z.AP, 5, True),
                z.AP_std,
                *[fmt(z[m], 5, True) for m in M[1:]],
            ]
            for _, z in C.sort_values(["comparison", "domain"]).iterrows()
        ],
        5,
    )
    emit(
        "abs",
        [
            [z.domain, z.arm, *z[metrics], z.AP_std]
            for _, z in T.query("panel=='public'").iterrows()
        ],
        5,
    )
    emit(
        "runs",
        [
            [
                z.domain,
                z.arm,
                *[
                    row(B, arm=z.arm, domain=z.domain, panel=z.panel, seed=s).AP
                    for s in [2025, 2026, 2027]
                ],
                z.own_AP,
                z.joint_AP,
                z.read_AP,
            ]
            for _, z in T.query("panel=='public'").iterrows()
        ],
        5,
    )
    for domain in ("SMD", "SKAB"):
        out = []
        for name, g in F.query("domain==@domain & panel=='public'").groupby("file"):
            y = g.groupby("arm").AP.mean()
            diff = g.pivot(index="seed", columns="arm", values="AP")
            diff = diff["DN-Read"] - diff["Clean-Read"]
            out.append(
                [
                    name.replace("machine-", "").replace(".csv", ""),
                    *y[A],
                    fmt(diff.mean(), 5, True),
                    *[fmt(x, 5, True) for x in diff],
                ]
            )
        assert len(out) == (28 if domain == "SMD" else 33)
        emit(domain, out, 5)
    out = []
    for name, g in read("target_by_record").query("domain=='SMD'").groupby("file"):
        y = g.groupby("arm").AP.mean()
        out.append(
            [
                name.replace("machine-", ""),
                str(g.lo.iloc[0]),
                str(g.hi.iloc[0]),
                *y[["Z", "S", "U", "NREF"]],
                fmt(y.U - y.S, 5, True),
                fmt(y.NREF - y.U, 5, True),
            ]
        )
    emit("perquery", out, 5)
    emit(
        "queries",
        [
            [
                z.domain,
                z.arm,
                *[
                    row(R, arm=z.arm, domain=z.domain, seed=s).AP
                    for s in range(2025, 2028)
                ],
                z.AP_std,
                *[
                    row(
                        read("target_risk"), domain=z.domain, arm=z.arm, group=g
                    ).joint_mse
                    for g in ["clean", "event"]
                ],
            ]
            for _, z in Q.iterrows()
        ],
        5,
    )
    emit(
        "intervals",
        [
            [z.domain, z.comparison, fmt(z.AP, 5, True), z.AP_std, z.lo, z.hi]
            for _, z in pd.concat([read("u_paired"), read("target_paired")])
            .sort_values("domain")
            .iterrows()
        ],
        5,
    )
    gg = (
        read("generic_paired")
        .query("panel=='public' & comparison=='Generic-Time'")
        .set_index("domain")
        .loc[D]
    )
    assert gg.AP_wins.tolist() == [3, 0, 3, 0]
    np.testing.assert_allclose(gg.AP, [0.00518, -0.00194, 0.01168, -0.00812], atol=5e-6)
    assert len(read("v3_traces")) == 600
    for dom in D:
        z = row(T, domain=dom, panel="public", arm="DN-Read")
        assert (
            round(z.AP, 5)
            == dict(PSM=0.49498, SWAT=0.71859, SMD=0.49109, SKAB=0.62685)[dom]
        )
    for _, z in read("mechanism").iterrows():
        raw = read("mechanism_seed")
        subset = raw[
            (raw.task == z.task)
            & (raw.direction == z.direction)
            & (raw.arm == z.arm)
            & (raw.level == z.level)
        ]
        assert len(subset) == 3
        np.testing.assert_allclose(subset.auc.mean(), z.auc, atol=1e-11)
    for domain in ["SMD", "SKAB"]:
        vs = F.query("domain==@domain & panel=='public'").groupby("arm").AP.mean()
        np.testing.assert_allclose(
            vs.loc[A],
            T.query("domain==@domain & panel=='public'").set_index("arm").AP.loc[A],
            atol=1e-11,
        )
    assert read("external_registry").bank.notna().all()
    emit(
        "directions",
        [
            [z.arm, z.task, z.direction, z.auc, z.auc_std]
            for _, z in L.query(
                "arm in ['Clean-Read','DN-Read'] & level=='system'"
            ).iterrows()
        ],
        5,
    )
    print(
        "Checked",
        len(reg),
        "registry rows,",
        len(E),
        "benchmark entries,",
        len(C) * 3,
        "paired AP effects and target contrasts.",
    )


if __name__ == "__main__":
    collect()


def panels():
    emit(
        "common",
        [
            [d, m, *row(E, domain=d, axis="CATCH intersection", method=m)[M]]
            for d in ["PSM", "SWaT", "SMD"]
            for m in ["CATCH", "DN-Read"]
        ],
    )
    emit(
        "design",
        [
            [
                k,
                *[
                    row(E, domain=d, axis="Public", method=k).AP
                    for d in ["PSM", "SWaT", "SMD", "SKAB"]
                ],
            ]
            for k in [
                "Own-G",
                "Time-G",
                "FrFT-G",
                "G-O0",
                "DN-All",
                "Clean-Read",
                "DN-Read",
            ]
        ],
        5,
    )
    emit(
        "comparison",
        [
            [label, *[fmt(row(C, domain=t, comparison=k).AP, 5, True) for t in D]]
            for k, label in zip(G, ["Path", "Access", "Restriction", "Perturbation"])
        ],
    )
    out = []
    for k in G[1:]:
        for t in D:
            z = intervals.query(
                "statistic==@k & domain==@t & panel=='public' & seed=='mean'"
            ).iloc[0]
            out.append([contrast(k), t, fmt(z.AP, 5, True), z.lo, z.hi])
    emit("support", out, 5)
    emit(
        "credit",
        [
            [
                t,
                *[
                    row(
                        read("target_mechanism"),
                        role=arm,
                        task="timing",
                        level="system",
                        direction="both",
                    ).auc
                    for arm in ["Z", "S", t, "NREF-" + t]
                ],
            ]
            for t in ["PSM", "SMD"]
        ],
        5,
    )
    out = []
    for x in ["Clean-Read", "DN-Read"]:
        for noise in [0.04, 0.4]:
            out.append(
                [
                    x,
                    str(noise),
                    *[
                        row(
                            read("noise"),
                            level="system",
                            task="timing",
                            arm=x,
                            direction=g,
                            noise=noise,
                        ).auc
                        for g in ["both", "gEL", "gLE"]
                    ],
                ]
            )
    emit("noise", out, 5)


if __name__ == "__main__":
    panels()
