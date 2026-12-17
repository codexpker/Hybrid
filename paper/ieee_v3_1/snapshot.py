"""Re-export the frozen aggregate tables only. Not needed for compilation."""

import hashlib
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parent
out = root / "data"
repo = root.parents[1]
base = Path("docs/experiments/lag_masked")
ir = base / "range_restoration/innovation_read"
index = []
for prefix, where, files in [
    (
        "",
        "clean_read_ablation",
        "main by_seed by_file chain primary external external_registry axes device_summary cases mechanism mechanism_seed noise background_intervals holdout ap_intervals event_summary",
    ),
    ("parent_", "preserved_own_read", "ap_intervals lambdas parameters preservation"),
    ("generic_", "time_generic_attribution", "main paired"),
    ("arch_", "generic_structure", "absolute"),
    ("u_", "dn_read_adapt", "paired"),
    (
        "target_",
        "dn_read_normal_reference",
        "main by_seed by_record paired risk coverage mechanism",
    ),
]:
    for name in files.split():
        src = ir / where / (name + ".csv")
        data = (repo / src).read_bytes().replace(b"\r\n", b"\n")
        dest = out / (prefix + name + ".csv")
        if name == "external_registry":
            df = pd.read_csv(repo / src, dtype=str, keep_default_na=False)
            df["source"] = df.source.map(lambda k: (base / k).as_posix())
            assert all((repo / s).is_file() for s in df.source)
            df.to_csv(dest, index=False, lineterminator="\n")
        else:
            dest.write_bytes(data)
        index.append([dest.name, src.as_posix(), hashlib.sha256(data).hexdigest()])
index.append(
    [
        "v3_traces.csv",
        str((ir / "clean_read_ablation/scores.csv").as_posix()),
        "Derived via extract_curves.py using events_seed.csv and metrics.csv",
    ]
)
pd.DataFrame(index, columns=["file", "repository_input", "source_sha256_LF"]).to_csv(
    out / "sources.csv", index=False, lineterminator="\n"
)
(out / "SHA256SUMS").write_bytes(
    "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
        for p in sorted(out.glob("*.csv"))
    ).encode()
)
