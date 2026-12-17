"""Build a reusable, axis-specific benchmark and its per-record provenance."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from .design import ARMS, SEEDS
from ..visibility_generic.tables import read, write

M = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC"]
CATCH = "CATCH intersection"
SCALE = "PSM normal training / SWaT normal prefix / SMD per-machine normal fit"
SOURCE = "TEP + HAI normal sources"
NAMES = {
    "A": "MMA",
    "C": "Historical raw reader",
    "sync_time": "Synchronous raw reader",
}


def domain(task):
    return "SMD" if task.startswith("machine-") else task


def historical(root):
    rr = root.parents[1]
    parent = rr.parent
    common = parent / "external_comparison"
    paper = rr / "paper_completion"

    def pub(p, name="entity"):
        return read(p, name).query("panel=='public'").copy()

    registry = pub(common, "axis_registry").set_index("task")
    assert len(registry) == 30
    catch = pub(common / "catch_common", "common_entity").query("method=='CATCH'")
    limited = (
        catch[["task", "start", "stop", "positives"]]
        .drop_duplicates()
        .set_index("task")
    )
    assert len(limited) == 30
    for t in registry.index:
        left = limited.loc[t]
        right = registry.loc[t]
        assert left.start == right.start and left.positives == right.positives
        assert right.stop - left.stop == (1344 if t == "SWAT" else 0)
    axes = pd.concat(
        [
            x.reset_index().assign(axis=key)
            for key, x in [("Public", registry), (CATCH, limited)]
        ]
    )
    axes["points"] = axes.stop - axes.start
    axes["domain"] = axes.task.map(domain)
    write(root, "axes", axes)
    bench = read(paper / "tables", "table1_long")
    pd.testing.assert_frame_equal(
        bench, read(rr / "factorial/tables", "table1_long"), check_exact=True
    )
    old = pub(parent, "references")
    pca = (
        pub(common / "baseline_completion")
        .query("method=='PCA'")
        .rename(columns={"bank_sha256": "bank"})
    )
    frozen = pub(rr / "confirmation/sealed")
    target = pub(paper).query("axis=='original'")
    dst = []
    for r in bench.itertuples(index=False):
        method = r.method
        dom = r.domain.replace("SWaT", "SWAT")
        axis = CATCH if r.panel == "CATCH coverage intersection" else "Public"
        permission = r.training
        scale = permission
        init = str(r.initialization) if pd.notna(r.initialization) else "Deterministic"
        if method in ["Ours", "MMA"]:
            key = "C" if method == "Ours" else "A"
            method = NAMES[key]
            if r.setting == "Z":
                a = "original" if axis == "Public" else "CATCH_common"
                data = frozen[
                    (frozen["mode"] == "Z") & (frozen.arm == key) & (frozen.axis == a)
                ]
                source = "range_restoration/confirmation/sealed/entity.csv"
                permission = SOURCE
            else:
                mode = "N" if init == "Source" else "scratch_N"
                data = target[(target["mode"] == mode) & (target.arm == key)]
                source = "range_restoration/paper_completion/entity.csv"
            scale = SCALE
        elif method in ["TranAD", "GDN", "Anomaly Transformer"]:
            key = method.replace(" ", "")
            data = target.query("arm==@key")
            source = "range_restoration/paper_completion/entity.csv"
            scale = SCALE + (
                " + validation residual median/IQR" if method == "GDN" else ""
            )
        elif method == "CATCH":
            data = catch.rename(columns={"bank_sha256": "bank"})
            source = "external_comparison/catch_common/common_entity.csv"
        elif method == "PCA" and dom != "PSM":
            data = pca
            source = "external_comparison/baseline_completion/entity.csv"
        else:
            key = "official" if method == "TimeRadar" else method
            data = old.query("arm==@key")
            source = "references.csv"
        m = data[data.task.map(domain) == dom].copy()
        ix = registry if axis == "Public" else limited
        assert len(m) == r.entities * (
            max(1, int(r.training_seeds)) if pd.notna(r.training_seeds) else 1
        ), (method, dom, len(m))
        for k in ["start", "stop", "positives"]:
            np.testing.assert_array_equal(m[k], ix.loc[m.task, k])
        vals = m.groupby("task")[M].mean()
        assert len(vals) == r.entities
        np.testing.assert_allclose(
            vals.mean(),
            [getattr(r, k) for k in M],
            rtol=0,
            atol=1e-10,
            err_msg=f"{method} {dom} {axis}",
        )
        assert m.bank.astype(str).str.fullmatch("[a-f0-9]{64}").all(), method
        for x in m.itertuples():
            dst.append(
                dict(
                    axis=axis,
                    domain=dom,
                    method=method,
                    setting=r.setting,
                    initialization=init,
                    permission=permission,
                    scale=scale,
                    context=r.context,
                    release=r.availability,
                    seed=x.seed if pd.notna(x.seed) else "single",
                    task=x.task,
                    start=x.start,
                    stop=x.stop,
                    positives=x.positives,
                    checkpoint=getattr(x, "checkpoint", ""),
                    bank=x.bank,
                    source=source,
                    **{k: getattr(x, k) for k in M},
                )
            )
    out = pd.DataFrame(dst)
    write(root, "external_registry", out)
    return out, axes


def build(root):
    out, axes = historical(root)
    keys = [
        "axis",
        "domain",
        "method",
        "setting",
        "initialization",
        "permission",
        "scale",
        "context",
        "release",
    ]
    items = []
    for key, g in out.groupby(keys, dropna=False):
        unit = g.groupby("seed")[M].mean()
        assert len(unit) * g.task.nunique() == len(g)
        items.append(
            dict(
                **dict(zip(keys, key)),
                runs=len(unit),
                entities=g.task.nunique(),
                index="external_registry.csv",
                **unit.mean().to_dict(),
                **unit.std().add_suffix("_sd").to_dict(),
            )
        )
    ir = root.parent
    sk = ir.parent / "factorial/skab"

    def add(
        dom,
        arm,
        v,
        index,
        axis="Public",
        context="192 / 16, five complementary masks",
        setting="Source",
        permission=SOURCE,
    ):
        n = {"SKAB": 33, "SMD": 28}.get(dom, 1)
        assert len(v) == 3 and v.seed.nunique() == 3
        items.append(
            dict(
                axis=axis,
                domain=dom,
                method=arm,
                setting=setting,
                initialization="Source",
                permission=permission,
                scale=SCALE
                if dom != "SKAB"
                else "Eligible anomaly-free record before first test, overlap excluded",
                context=context,
                release="Window endpoint",
                runs=3,
                entities=n,
                index=index,
                **v[M].mean().to_dict(),
                **v[M].std().add_suffix("_sd").to_dict(),
            )
        )

    for a, g in read(sk, "seeds").groupby("arm"):
        assert len(read(sk, "banks").query("arm==@a")) == 3
        add("SKAB", NAMES[a], g, "../../factorial/skab/banks.csv")
    sync = read(ir.parent / "factorial", "entity").query(
        "panel=='public' & axis=='original'"
    )
    for dom, g in sync.groupby(sync.task.map(domain)):
        for k in ["start", "stop", "positives"]:
            np.testing.assert_array_equal(
                g[k], axes.query("axis=='Public'").set_index("task").loc[g.task, k]
            )
        add(
            dom,
            "Synchronous raw reader",
            g.groupby("seed", as_index=False)[M].mean(),
            "../../factorial/entity.csv",
        )
    own = read(ir / "generic_structure", "absolute").query("stage=='G'")
    banks = read(ir / "generic_structure", "banks").query("stage=='G'")
    for (dom, mode), g in own.groupby(["domain", "mode"]):
        assert banks.query("mode==@mode").model.nunique() == 3
        if mode != "Time":
            add(
                dom,
                mode + "-G",
                g,
                "../generic_structure/banks.csv",
                setting="Generic",
                permission=SOURCE + " + Gaussian ranking",
            )
    m = read(root, "metrics").query("panel=='public'")
    original = axes.query("axis=='Public'").set_index("task")
    for k, k2 in [("lo", "start"), ("hi", "stop"), ("positives", "positives")]:
        q = m[m.domain != "SKAB"]
        np.testing.assert_array_equal(q[k], original.loc[q.task, k2])
    extra = read(root, "catch_swat")
    assert (
        len(extra) == 15
        and extra.start.eq(495611).all()
        and extra.stop.eq(943512).all()
        and extra.positives.eq(54621).all()
    )
    for (dom, a), g in m.groupby(["domain", "arm"]):
        h = (
            g.groupby(["file", "seed"], as_index=False)[M]
            .mean()
            .groupby("seed", as_index=False)[M]
            .mean()
        )
        if a == "G-M0":
            np.testing.assert_allclose(
                h[M],
                own.query("mode=='Time' & domain==@dom").sort_values("seed")[M],
                atol=1e-10,
                rtol=0,
            )
        assert a in ARMS and sorted(h.seed) == list(SEEDS)
        opt = dict(
            arm="Time-G" if a == "G-M0" else a,
            setting="Generic"
            if a.startswith("G-")
            else "Read continuation"
            if a != "DN-All"
            else "Full continuation",
            permission=SOURCE
            + " + Gaussian ranking"
            + (
                ""
                if a.startswith("G-")
                else " + 2000 normal and "
                + ("clean" if a == "Clean-Read" else "denoising")
                + " auxiliary updates"
            ),
            context="192 / 16, five mask pairs, "
            + ("common masks" if a == "G-M0" else "open peers"),
        )
        add(dom, v=h, index="scores.csv", **opt)
        if dom != "SKAB":
            add(
                dom,
                v=extra[extra.arm == a] if dom == "SWAT" else h,
                index="scores.csv + catch_swat.csv" if dom == "SWAT" else "scores.csv",
                axis=CATCH,
                **opt,
            )
    z = pd.DataFrame(items)
    z["label_access"] = (
        "No evaluation anomaly labels for fitting; normal data as specified"
    )
    z["axis_index"] = np.where(z.domain == "SKAB", "segments.csv", "axes.csv")
    assert not z.duplicated(keys[:5]).any()
    z["domain"] = z.domain.replace({"SWAT": "SWaT"})
    write(root, "external", z.sort_values(keys[:5]))
    print(len(z), "benchmark entries")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
