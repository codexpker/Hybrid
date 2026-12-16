from pathlib import Path
import csv

ROOT = Path("results/lag_masked_preserved_own_read_v1")
SEEDS = (2025, 2026, 2027)
ARMS = ("G-M0", "G-O0", "DN-All", "DN-Read")
PAIRS = (
    ("G-O0", "G-M0"),
    ("DN-All", "G-O0"),
    ("DN-Read", "DN-All"),
    ("DN-Read", "G-M0"),
    ("DN-Read", "G-O0"),
)
PARENTS = dict(
    zip(
        SEEDS,
        (
            "92770607e086704db3e1a23c3f36eea36f07a67edd1e244286b8042d62e86a34",
            "36be825d6ed0f773e84d9566a6051b7e54216fac162541fa9f6535254f058991",
            "3e8bdaf20dbc7661a83d3bc3add09b66f15389c85bd91a47f41db766622a9c1f",
        ),
        strict=True,
    )
)
READ = ("query", "key", "value", "band", "band_weight", "output", "guide")


def parent(archive, seed):
    with (archive / "generic_structure/models.csv").open(encoding="utf8") as f:
        (row,) = [
            v
            for v in csv.DictReader(f)
            if (v["kind"], v["mode"], v["stage"], int(v["seed"]))
            == ("real", "Time", "G", seed)
        ]
    assert (
        row["checkpoint"] == PARENTS[seed]
        and row["path"]
        == f"results/lag_masked_generic_structure_v1/real/Time/{seed}/GenericS/final.pt"
    )
    return row


def group(name):
    a, b, *_ = name.split(".")
    if a in ("encoder", "head"):
        return a
    assert a == "read" and b in (*READ, "ar", "order"), name
    return b


def active(k, arm):
    assert arm in ARMS[2:]
    return group(k) in READ or (arm == "DN-All" and group(k) != "order")
