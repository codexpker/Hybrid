"""Read-only consistency checks on summary files. No model or record access."""
import csv
from math import isclose
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
METRICS = ("AP", "ROC_AUC", "VUS_PR", "VUS_ROC")


def data(table):
    with (ROOT / (table + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def check(test, message):
    if not test:
        raise ValueError(message)


def close(x, y):
    check(isclose(float(x), float(y), abs_tol=1e-10, rel_tol=0), (x, y))


def paired(table, label, domain, n):
    rows = [x for x in data(table) if x.get("comparison", x.get("contrast")) == label]
    tasks = sorted({x["task"] for x in rows if (x["task"].startswith("machine-")
                    if domain == "SMD" else x["task"].lower() == domain.lower())})
    seeds = sorted({x["seed"] for x in rows})
    check(len(tasks) == n and len(seeds) == 3, (table, label, domain))
    pairs = {(x["task"], x["seed"]): x for x in rows}
    check(len(pairs) == len(rows), "duplicate device-run record")
    return {k: [mean(float(pairs[t, s][k]) for t in tasks) for s in seeds] for k in METRICS}


def row(table, domain, panel, method, setting, init, n):
    matches = [x for x in data(table) if (x["domain"], x["panel"], x["method"],
               x["setting"], x["initialization"]) == (domain, panel, method, setting, init)]
    check(len(matches) == 1, (domain, panel, method, setting, init))
    item = matches[0]
    close(item["entities"], n)
    close(item["training_seeds"], 3)
    return item


for domain in ("PSM", "SWaT", "SMD"):
    n = 28 if domain == "SMD" else 1
    public = row("Table1", domain, "Frozen after shared normal-source training", "Ours", "Z", "Source", n)
    structure = row("Table3", domain, "Matched source training", "Ours", "Full read", "MMA", n)
    runs = paired("OrderEffects", "Contextual", domain, n)
    for k in METRICS:
        close(public[k], structure[k])
        close(mean(runs[k]), public[k])
        close(stdev(runs[k]), public[k + "_sd"])
    for file, panel, key, a, b, count in (
        ("MixedEffects", "Mixed target learning", "Proposed-U minus Proposed-S", "U", "S", n),
        ("EventEffects", "Fixed-event support and matched references",
         "Proposed-F minus Proposed-normal_support", "F", "Support", 10 if n == 28 else 1)):
        lhs, rhs = [row("Table2", domain, panel, "Ours", x, "Source", count) for x in (a, b)]
        effects = paired(file, key, domain, count)
        for k in METRICS:
            close(mean(effects[k]), float(lhs[k]) - float(rhs[k]))
    print(domain, "public and paired target contrasts agree on all four metrics")
