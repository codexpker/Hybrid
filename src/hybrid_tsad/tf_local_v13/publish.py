"""Create a public copy without absolute event boundaries. Preserve the private receipts."""

import shutil
import pandas as pd
from .plan import ROOT, OUT, SRC, read, write, digest


def run():
    dst = ROOT / "public_export"
    dst.mkdir(exist_ok=False)
    idx = read(OUT / "index.json")
    for name, h in idx["files"].items():
        assert digest(OUT / name) == h
        if name != "events.csv.gz":
            shutil.copyfile(OUT / name, dst / name)
    proof = read(ROOT / "event_sensitivity.json")
    assert proof["seal"] == idx["seal"] and proof["sha"] == digest(
        ROOT / "event_sensitivity.csv"
    )
    assert proof["script"] == digest(SRC / "event_sensitivity.py")
    e = pd.read_csv(OUT / "events.csv.gz", float_precision="round_trip")
    keys = ["panel", "domain", "task", "start", "end"]
    ids = e[keys].drop_duplicates().sort_values(keys)
    ids["event_id"] = ids.groupby(keys[:3]).cumcount() + 1
    extra = pd.read_csv(
        ROOT / "event_sensitivity.csv", float_precision="round_trip"
    ).assign(panel="public")
    for frame, name in [(e, "events.csv.gz"), (extra, "event_sensitivity.csv")]:
        red = frame.merge(ids, on=keys, how="left", validate="many_to_one").drop(
            columns=["start", "end"]
        )
        assert red.event_id.notna().all()
        red.to_csv(
            dst / name,
            index=False,
            float_format="%.17g",
            compression={"method": "gzip", "compresslevel": 3, "mtime": 0}
            if name.endswith(".gz")
            else None,
        )
        idx["files"][name] = digest(dst / name)
    idx["private_index_digest"] = digest(OUT / "index.json")
    idx["private_events_digest"] = digest(OUT / "events.csv.gz")
    idx["publish_code"] = digest(SRC / "publish.py")
    proof["private_sha"] = proof["sha"]
    proof["sha"] = idx["files"]["event_sensitivity.csv"]
    write(dst / "event_sensitivity.json", proof)
    idx["files"]["event_sensitivity.json"] = digest(dst / "event_sensitivity.json")
    write(dst / "index.json", idx)


if __name__ == "__main__":
    run()
