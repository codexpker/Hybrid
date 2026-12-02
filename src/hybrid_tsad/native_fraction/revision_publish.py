"""Gather complete panels and receipts; no model selection in the writer."""

import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from .revision import OUT
from .train import ROOT as OLD, write

MET = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC"]


def run():
    dest = OUT / "published"
    dest.mkdir(exist_ok=True)
    files = sorted((OUT / "banks").glob("*/*/receipt.json"))
    assert len(files) == 822, len(files)  # 540 Z, 180 N, 90 adaptation, 12 initial F
    rows = []
    banks = []
    eligible = set()
    for f in files:
        d = json.loads(f.read_text())
        m = pd.read_csv(
            f.with_name("metrics.csv"),
            engine="python",
            dtype={"bank": str, "parent": str},
        )
        assert len(m) > 0 and (m.bank == d["bank"]).all()
        if d["input"]["eligible"]:
            eligible.add(d["task"])
        rows.append(m)
        banks.append(
            dict(
                task=d["task"],
                seed=d["seed"],
                variant=d["variant"],
                mode=d["mode"],
                parent=d["parent"],
                bank=d["bank"],
                seconds=d["seconds"],
                input=d["input"]["numeric"],
                plan=d["input"]["plan"],
                theta=json.dumps(d["theta"]),
                path=str(f.with_name("scores.npz")),
            )
        )
    assert len(eligible) == 12
    d = pd.concat(rows, ignore_index=True)
    d["domain"] = d.task.where(~d.task.str.startswith("machine"), "SMD")
    assert not d.duplicated(["task", "seed", "variant", "name", "panel"]).any()
    d.to_csv(dest / "entity.csv", index=False)
    archive = pd.read_csv(OLD / "published/entity.csv")
    old = d[(d.variant == "old") & (d.name == "Z_raw")]
    check = old.merge(
        archive[(archive.arm == "adaptive") & (archive["mode"] == "Z")],
        on=["task", "seed", "panel", "start", "stop", "positives"],
        validate="one_to_one",
    )
    assert len(check) == 180
    axes = old[["task", "panel", "start", "stop", "positives"]].drop_duplicates()
    assert len(axes) == 60 and len(d) == 2694
    assert len(d.merge(axes, on=list(axes), validate="many_to_one")) == len(d)
    err = {k: (check[k + "_x"] - check[k + "_y"]).abs().max() for k in MET}
    banks = pd.DataFrame(banks)
    banks.to_csv(dest / "banks.csv", index=False)
    mm = []
    for cohort, df in [
        ("available", d),
        ("eligible", d[d.task.isin(eligible) & d.panel.eq("query")]),
    ]:
        g = df.groupby(["domain", "seed", "variant", "name", "panel"])
        x = g[MET].mean()
        x["entities"] = g.size()
        x["cohort"] = cohort
        mm.append(x.reset_index())
    macro = pd.concat(mm)
    macro.to_csv(dest / "seed_macro.csv", index=False)
    pairs = []

    def sub(v, k, p):
        return d[(d.variant == v) & (d.name == k) & (d.panel == p)].set_index(
            ["domain", "task", "seed", "start", "stop"]
        )[MET]

    for l, r, p in [
        (("scale", "Z_raw"), ("old", "Z_raw"), "public"),
        (("old", "Z_tail"), ("old", "Z_raw"), "public"),
        (("scale", "Z_tail"), ("old", "Z_raw"), "public"),
        (("full", "Z_tail"), ("scale", "Z_tail"), "public"),
        (("full", "Z_tail"), ("old", "Z_raw"), "public"),
        (("full", "Z_tail"), ("time", "Z_tail"), "public"),
        (("full", "Z_tail"), ("fourier", "Z_tail"), "public"),
        (("full", "U"), ("full", "Z_tail"), "query"),
        (("full", "F"), ("full", "Z_tail"), "query"),
        (("full", "F"), ("full", "normal_support"), "query"),
        (("full", "F"), ("full", "random_F"), "query"),
    ]:
        u, v = sub(*l, p), sub(*r, p)
        ix = u.index.intersection(v.index)
        diff = (u.loc[ix] - v.loc[ix]).reset_index()
        diff["contrast"] = "/".join(l) + " minus " + "/".join(r)
        diff["panel"] = p
        pairs.append(diff)
    pairs = pd.concat(pairs)
    pairs.to_csv(dest / "entity_pairs.csv", index=False)
    paired = pairs.groupby(["contrast", "domain", "seed"])[MET].mean().reset_index()
    paired.to_csv(dest / "paired.csv", index=False)
    models = []
    curves = []
    for f in sorted((OUT / "models").glob("*/*/receipt.json")):
        m = json.loads(f.read_text())
        for step, nll, a in m.pop("curve"):
            curves.append(
                dict(
                    domain=m["domain"],
                    variant=m["variant"],
                    seed=m["seed"],
                    init=m["init"],
                    step=step,
                    nll=nll,
                    order=a,
                )
            )
        models.append(
            dict(
                domain=m["domain"],
                variant=m["variant"],
                seed=m["seed"],
                init=m["init"],
                select=m["selected"],
                steps=m["steps"],
                plan=m["plan"],
                parent=m["parent"],
                sha=m["sha256"],
                file=str(f.with_name("selected.pt")),
                seconds=m["seconds"],
            )
        )
        if m["domain"] == "source":
            old_plan = json.loads(
                (
                    OLD
                    / "models/source"
                    / f"adaptive_{m['seed']}_fresh"
                    / "receipt.json"
                ).read_text()
            )["plan"]
            assert m["plan"] == old_plan
    models = pd.DataFrame(models)
    assert len(models) == 33
    models.to_csv(dest / "models.csv", index=False)
    pd.DataFrame(curves).to_csv(dest / "curves.csv", index=False)
    cal = []
    for f in (OUT / "calibration").glob("*/*.json"):
        r = json.loads(f.read_text())
        for row in r["coverage"]:
            cal.append(
                dict(
                    file=str(f),
                    parent=r["parent"],
                    **row,
                    reference=json.dumps(r["ref"]),
                )
            )
    pd.DataFrame(cal).to_csv(dest / "normal_calibration.csv", index=False)
    files = [
        *OUT.glob("normal_*.csv"),
        *OUT.glob("oracle*.csv"),
        *OUT.glob("controlled.csv"),
        *OUT.glob("target_normal_coverage.csv"),
        OUT / "all_oracle_auc.csv",
        OUT / "all_oracle_variables.csv.gz",
        OUT / "low_noise_fit.csv",
        OUT / "swat_events.csv",
        OUT / "gradient_check.json",
    ]
    for f in files:
        shutil.copyfile(f, dest / f.name)
    out = []
    for keys, g in pd.read_csv(OUT / "controlled.csv").groupby(["width", "lag"]):
        for an, base, local in [
            ("extra_delay", "clean", "local_cross"),
            ("extra_delay", "propagated", "local_cross"),
            ("weak", "clean", "local_cross"),
            ("weak", "weak_propagated", "local_cross"),
            ("self_lag", "clean", "local_self"),
            ("self_lag", "self_input", "local_self"),
        ]:
            for stat in (local, "system", "raw_system"):
                pair = g.pivot(index="record", columns="edit", values=stat)
                a, b = pair[an], pair[base]
                out.append(
                    dict(
                        width=keys[0],
                        lag=keys[1],
                        positive=an,
                        control=base,
                        stat=stat,
                        auc=roc_auc_score(
                            np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]
                        ),
                        signed_difference=(a - b).mean(),
                    )
                )
    pd.DataFrame(out).to_csv(dest / "controlled_auc.csv", index=False)
    pilot = Path("results/native_fraction_revision_scale_pilot")
    pil = [
        json.loads(f.read_text()) for f in (pilot / "models").glob("*/*/receipt.json")
    ]
    pd.DataFrame(
        [
            dict(
                variant=r["variant"],
                curve=json.dumps(r["curve"]),
                seconds=r["seconds"],
                sha256=r["sha256"],
            )
            for r in pil
        ]
    ).to_csv(dest / "normal_only_pilot.csv", index=False)
    write(
        dest / "cost.json",
        dict(
            models=len(models),
            banks=len(banks),
            metric_rows=len(d),
            model_seconds=models.seconds.sum(),
            bank_seconds=banks.seconds.sum(),
            old_reproduction_max_metric_error=err,
            pilot_training_seconds=sum(r["seconds"] for r in pil),
            pilot_unused_bank_seconds=sum(
                json.loads(f.read_text())["seconds"]
                for f in (pilot / "banks").glob("*/*/receipt.json")
            ),
        ),
    )


if __name__ == "__main__":
    run()
