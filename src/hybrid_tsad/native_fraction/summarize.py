"""Build entity, paired, macro and provenance tables exclusively from completed receipts."""

import json
import shutil

import pandas as pd

from .evaluate import matrix
from .train import ROOT, W, digest, write

MET = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC"]


def build():
    pub = ROOT / "published"
    pub.mkdir(exist_ok=True)
    rows, meta, models, bankids, eligible = [], [], [], [], []
    for task, arm, seed, mode in matrix():
        path = ROOT / "banks" / task / f"{arm}_{seed}_{mode}"
        if (path / "skip.json").exists():
            assert mode == "random_F"
            continue
        cfg = json.loads((path / "bank.json").read_text())
        rows.append(pd.read_csv(path / "metrics.csv"))
        bankids.append(
            dict(
                task=task,
                arm=arm,
                seed=seed,
                mode=mode,
                bank=str(path / "scores.npz"),
                sha256=cfg["sha256"],
                parent=cfg["parent"],
                plan=cfg["input_identity"]["plan"],
                input=cfg["input_identity"]["numeric"],
                seconds=cfg["seconds"],
                adaptation_and_training_features_seconds=cfg[
                    "adaptation_and_fit_features_seconds"
                ],
                coeff=json.dumps(cfg["coeff"]),
            )
        )
        if cfg["input_identity"]["eligible"]:
            eligible.append(task)
    for path in (ROOT / "models").glob("*/*/receipt.json"):
        row = json.loads(path.read_text())
        for step, nll, a in row.pop("curve"):
            meta.append(
                dict(
                    domain=row["domain"],
                    arm=row["arm"],
                    seed=row["seed"],
                    init=row["init"],
                    step=step,
                    normal_select_nll=nll,
                    mean_order=a,
                )
            )
        row["checks"] = json.dumps(row["checks"])
        models.append(dict(row, path=str(path.with_name("selected.pt"))))
    b = pd.DataFrame(bankids)
    models = pd.DataFrame(models)
    assert len(models) == 31 and len(b) == 470 and len(set(eligible)) == 12
    assert (models.groupby(["domain", "seed"]).plan.nunique() == 1).all()
    b.to_csv(pub / "bank_manifest.csv", index=False)
    models.to_csv(pub / "weights.csv", index=False)
    pd.DataFrame(meta).to_csv(pub / "normal_select.csv", index=False)
    data = pd.concat(rows, ignore_index=True)
    assert (
        len(data) == 910
        and not data.duplicated(["task", "arm", "mode", "seed", "panel"]).any()
    )
    ref = pd.read_csv(W / "results/local_evidence_v1/published/entity.csv")
    axes = ref[ref.method == "Z"].set_index(["task", "panel"])
    for (task, panel), group in data.groupby(["task", "panel"]):
        for key in ("start", "stop", "positives"):
            assert (group[key] == axes.loc[(task, panel), key]).all()
    data.to_csv(pub / "entity.csv", index=False)
    data["domain"] = data.task.where(~data.task.str.startswith("machine"), "SMD")

    def summarize(df, cohort):
        keys = ["domain", "arm", "mode", "panel", "seed"]
        g = df.groupby(keys, as_index=False)
        out = g[MET].mean()
        out["entities"] = g.size()["size"]
        out["valid_AP"] = g.AP.count().AP
        out["cohort"] = cohort
        return out

    m = pd.concat(
        [
            summarize(data, "available"),
            summarize(
                data[data.task.isin(eligible) & data.panel.eq("query")], "F_eligible"
            ),
        ]
    )
    m.to_csv(pub / "seed_macro.csv", index=False)
    groups = ["domain", "arm", "mode", "panel", "cohort", "entities", "valid_AP"]
    summ = m.groupby(groups)[MET].agg(["mean", "std"])
    summ.columns = ["_".join(x) for x in summ.columns]
    summ["training_seeds"] = m.groupby(groups).size()
    summ.reset_index().to_csv(pub / "summary.csv", index=False)
    pairs = []
    for arm, mode, base_arm, base_mode, panel in [
        *(
            ("adaptive", "Z", arm, "Z", "public")
            for arm in ("time", "fourier", "fine", "immediate", "self", "isotropic")
        ),
        ("adaptive", "U", "adaptive", "Z", "query"),
        ("adaptive", "F", "adaptive", "Z", "query"),
        ("adaptive", "F", "adaptive", "U", "query"),
        ("adaptive", "F", "adaptive", "normal_support", "query"),
        ("adaptive", "F", "adaptive", "random_F", "query"),
        ("adaptive", "N_source", "adaptive", "N_fresh", "public"),
        ("adaptive", "N_source", "adaptive", "Z", "public"),
    ]:

        def pick(a, v):
            return data[
                (data.arm == a) & (data["mode"] == v) & (data.panel == panel)
            ].set_index(["domain", "task", "seed", "start", "stop"])[MET]

        left, right = pick(arm, mode), pick(base_arm, base_mode)
        join = left.index.intersection(right.index)
        dif = (left.loc[join] - right.loc[join]).reset_index()
        dif["contrast"] = f"{arm}/{mode} - {base_arm}/{base_mode}"
        dif["panel"] = panel
        pairs.append(dif)
    d = pd.concat(pairs)
    d.to_csv(pub / "entity_pairs.csv", index=False)
    key = ["contrast", "panel", "domain", "seed"]
    paired = d.groupby(key)[MET].mean()
    paired["entities"] = d.groupby(key).size()
    paired["valid_AP"] = d.groupby(key).AP.count()
    for col, op in (("AP_win", "gt"), ("AP_tie", "eq"), ("AP_loss", "lt")):
        paired[col] = d.groupby(key).AP.apply(lambda t: getattr(t, op)(0).sum())
    paired["AP_entity_median"] = d.groupby(key).AP.median()
    paired.reset_index().to_csv(pub / "paired.csv", index=False)
    ex = ref[
        ref.method.isin(
            [
                "official",
                "LEFT",
                "CATCH_0",
                "CATCH_1",
                "CATCH_2",
                "PCA",
                "DADA",
                "TimeRCD",
                "Level deviation",
                "V",
            ]
        )
        & ref.panel.eq("public")
    ].copy()
    agreement = pd.read_csv(
        W / "results/normal_agreement_target_v1/published/entity.csv"
    )
    old = agreement[(agreement.method == "Z") & (agreement.panel == "public")].copy()
    assert len(old) == 30
    for row in old.itertuples():
        assert (row.start, row.stop, row.positives) == tuple(
            axes.loc[(row.task, "public"), ["start", "stop", "positives"]]
        )
    old["method"] = "Archived conditional normality"
    ex = pd.concat([ex, old], ignore_index=True)
    ex["domain"] = ex.task.where(~ex.task.str.startswith("machine"), "SMD")
    ex.to_csv(pub / "external_entity.csv", index=False)
    ex.groupby(["method", "domain"])[MET].mean().reset_index().to_csv(
        pub / "external.csv", index=False
    )
    for file in (
        "probe.csv",
        "probe_points.csv",
        "probe.json",
        "density_checks.json",
        "metric_check.json",
        "real_metric_check.json",
        "decomposition.csv",
    ):
        shutil.copy2(ROOT / file, pub / file)
    order = pd.concat(
        [pd.read_csv(ROOT / f"order_check_{seed}.csv") for seed in (2025, 2026, 2027)]
    )
    assert len(order) == 90
    order.to_csv(pub / "order_intervention.csv", index=False)
    order_seconds = sum(
        json.loads((ROOT / f"order_cost_{s}.json").read_text())["seconds"]
        for s in (2025, 2026, 2027)
    )
    write(
        pub / "cost.json",
        dict(
            order_intervention_seconds=order_seconds,
            training_job_seconds=models.groupby("domain").seconds.sum().to_dict(),
            successful_bank_job_seconds=b.seconds.sum(),
            of_which_fit_features_and_adaptation_seconds=b.adaptation_and_training_features_seconds.sum(),
            probe_seconds=json.loads((ROOT / "probe.json").read_text())["seconds"],
            archived_reference=digest(
                W / "results/local_evidence_v1/published/entity.csv"
            ),
            verified_source_parents=13,
            normal_trainings=18,
            banks=len(b),
            metric_rows=len(data),
        ),
    )


if __name__ == "__main__":
    build()
