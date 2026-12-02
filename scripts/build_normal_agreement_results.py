"""Render three fixed panels and paired machine distributions from endpoint metrics."""

import argparse

import csv

import statistics as st

from pathlib import Path


METRICS = ("AP", "ROC_AUC", "VUS_PR", "VUS_ROC")


def rows(p):

    with p.open(newline="", encoding="utf-8-sig") as f:

        return list(csv.DictReader(f))


def write(p, items):

    with p.open("w", newline="", encoding="utf-8") as f:

        out = csv.DictWriter(f, fieldnames=list(items[0]), lineterminator="\n")

        out.writeheader()

        out.writerows(items)


def build(folder):

    records = rows(folder / "entity.csv")

    eligible = {
        r["task"]
        for r in rows(folder / "support.csv")
        if r["eligible"].lower() == "true"
    }

    machines = sorted(
        r["task"]
        for r in rows(folder / "support.csv")
        if r["task"].startswith("machine-")
    )

    assert len(machines) == 28 and len(set(machines) & eligible) == 10

    keyed = {(r["task"], r["panel"], r["method"]): r for r in records}

    assert len(keyed) == len(records)

    macros = []

    paired = []

    per = []

    table = [
        "# Conditional normality on public multivariate time series",
        "",
        "Values are in raw metric units. Each SMD machine receives equal weight. SMD10 uses the ten eligible machines on their original isolated QUERY. The project detector uses one development seed. CATCH cells give mean and sample SD across its three archived runs. Whole-window external scores retain their later availability.",
        "",
    ]

    methods = {
        "public": [
            "Z",
            "archived_local_Z",
            "V",
            "native_Z",
            "official",
            "LEFT",
            "DADA",
            "TimeRCD",
            "CATCH",
            "PCA",
            "Level deviation",
        ],
        "query": [
            "Z",
            "U",
            "F",
            "normal",
            "no_project_F",
            "archived_local_Z",
            "archived_local_U",
            "archived_local_F",
            "native_Z",
            "native_U",
            "native_F",
        ],
        "mechanism": ["Z", "V", "tf", "relation", "raw", "mismatch"],
    }

    cohorts = [
        ("PSM", ["PSM"]),
        ("SWaT", ["SWAT"]),
        ("SMD", machines),
        ("SMD10", sorted(set(machines) & eligible)),
    ]

    def value(d, p, m):

        return keyed.get((d, p, m))

    for p in ("public", "query"):

        for group, ds in cohorts:

            if group == "SMD10" and p == "public":

                continue

            for method in sorted({r["method"] for r in records}):

                arr = [value(d, p, method) for d in ds]

                if any(r is None for r in arr):

                    continue

                scores = {
                    metric: st.mean(float(r[metric]) for r in arr) for metric in METRICS
                }

                macros.append(
                    dict(cohort=group, panel=p, method=method, n=len(ds), **scores)
                )

            pairs = [
                ("Z", m)
                for m in (
                    "V",
                    "tf",
                    "relation",
                    "raw",
                    "mismatch",
                    "archived_local_Z",
                    "native_Z",
                )
            ]

            if p == "query":

                pairs += [
                    ("U", "Z"),
                    ("F", "Z"),
                    ("F", "U"),
                    ("F", "normal"),
                    ("F", "no_project_F"),
                ]

            for left, right in pairs:

                a = [(value(d, p, left), value(d, p, right)) for d in ds]

                if any(None in pair for pair in a):

                    continue

                for x, y in a:

                    assert (x["start"], x["stop"], x["positives"]) == (
                        y["start"],
                        y["stop"],
                        y["positives"],
                    )

                v = [
                    {metric: float(x[metric]) - float(y[metric]) for metric in METRICS}
                    for x, y in a
                ]

                per.extend(
                    dict(cohort=group, panel=p, task=d, left=left, right=right, **vec)
                    for d, vec in zip(ds, v)
                )

                for m in METRICS:

                    z = [vv[m] for vv in v]

                    paired.append(
                        dict(
                            cohort=group,
                            panel=p,
                            left=left,
                            right=right,
                            metric=m,
                            n=len(z),
                            mean=st.mean(z),
                            median=st.median(z),
                            device_sd=st.stdev(z) if len(z) > 1 else "",
                            wins=sum(t > 0 for t in z),
                            ties=z.count(0),
                            losses=sum(t < 0 for t in z),
                        )
                    )

    for label, ms in methods.items():

        for p in (("public", "query") if label == "mechanism" else (label,)):

            table += [
                {
                    "public": "## Public detector comparison",
                    "query": "## Target modes on isolated QUERY",
                    "mechanism": f"## Readout controls on {p}",
                }[label],
                "",
            ]

            groups = [c for c, ds in cohorts if c != "SMD10" or p == "query"]

            for m in METRICS:

                table += [
                    f"### {m}",
                    "",
                    "|Method|" + "|".join(groups) + "|",
                    "|---|" + "---:|" * len(groups),
                ]

                for method in ms:

                    cells = [
                        next(
                            (
                                f"{r[m]:.6f}"
                                for r in macros
                                if (r["cohort"], r["method"], r["panel"])
                                == (g, method, p)
                            ),
                            "NA",
                        )
                        for g in groups
                    ]

                    if method == "CATCH":

                        cells = []

                        for group in groups:

                            values = [
                                r[m]
                                for r in macros
                                if r["cohort"] == group
                                and r["panel"] == p
                                and r["method"] in {"CATCH_0", "CATCH_1", "CATCH_2"}
                            ]

                            cells.append(
                                f"{st.mean(values):.6f} ± {st.stdev(values):.6f}"
                                if len(values) == 3
                                else "NA"
                            )

                    if any(cell != "NA" for cell in cells):

                        table.append("|" + method + "|" + "|".join(cells) + "|")

                table.append("")

    write(folder / "macro.csv", macros)

    write(folder / "paired.csv", paired)

    write(folder / "entity_pairs.csv", per)

    (folder / "TABLES.md").write_text(
        "\n".join(table).rstrip() + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument("folder", type=Path)

    build(p.parse_args().folder)
