"""Verify and export the six adapters with their shared Time source references."""

from hashlib import sha256
import json
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED
import torch
import pandas as pd
from .time_adapt import (
    ROOT,
    SEEDS,
    DOMAINS,
    paths,
    old,
    ck,
    load,
    read,
    digest,
    write,
    prev,
)
from .time_adapt_score import jobs, dest
from .time_adapt_evaluate import TAB, collect


def export():
    TAB.mkdir(exist_ok=True, parents=True)
    rows = []
    dynamics = []
    curves = []
    receipt = []
    inputs = []
    with ZipFile(ROOT / "TimeG.zip", "w", compression=ZIP_DEFLATED) as z:
        with ZipFile(prev.ROOT / "Inference.zip") as code:
            for n in code.namelist():
                if n.startswith("src/"):
                    z.writestr(n, code.read(n))
        z.writestr(
            "README.md",
            """# Time-G independent inference

The archive contains three normal starts, three matched Generic continuations and six independent adapters. For each training seed, the SMD adapter shares its weights across all 28 files. Each standardized float32 input has shape [batch,192,channels]. Preserve original column order and training preprocessing, window within one file and use column zero of the output at the window end. Columns one and two are pure residual diagnostics. Dependencies are PyTorch, NumPy and torch-frft.

    export PYTHONPATH=src
    python -m hybrid_tsad.lag_masked.correspondence_predict infer models/2025/PSM-U.pt windows.npy scores.npy cpu

Use SMD-U.pt for SMD or Z.pt and S.pt for the two common references. All states have model_type innovation_C, corresponding to the temporal-coordinate model. Weights and inputs are for authorized internal use.
""",
        )
        for s in SEEDS:
            base = old(s)
            source = read(ck("PSM", s, "S").with_name("done.json"))
            assert source["config"] == digest(base / "real/fixed.json")
            assert source["parent"] == digest(ck("PSM", s, "Z"))
            initial, _ = load(ck("PSM", s, "Z"), "cpu")

            def group(m):
                return {k: v.detach().cpu() for k, v in m.named_parameters()}

            ref = group(initial)
            for stage, d in [
                ("Z", "shared"),
                ("S", "shared"),
                ("U", "PSM"),
                ("U", "SMD"),
            ]:
                name = stage if stage != "U" else d + "-U"
                file = ck(d, s, stage)
                meta = read(file.with_name("done.json"))
                model, state = load(file, "cpu")
                assert meta["seed"] == s and state["model_type"] == "innovation_C"
                h = digest(file)
                if stage == "Z":
                    assert meta["selected_sha"] == h
                    risk = read(file.with_name("curve.json"))
                    assert min(risk, key=lambda r: r["select"])["step"] == state["step"]
                else:
                    assert all(
                        source[k] == meta[k]
                        for k in [
                            "scale",
                            "weight",
                            "plan",
                            "parent",
                            "config",
                            "pairs",
                        ]
                    )
                    assert meta["checkpoint"] == h and state["step"] == 2000
                    logs = [
                        json.loads(q)
                        for q in file.with_name("curve.jsonl").read_text().splitlines()
                    ]
                    assert [r["step"] for r in logs] == [1, *range(100, 2001, 100)]
                    for r in logs:
                        curves.append(dict(seed=s, domain=d, stage=stage, **r))
                if stage == "U":
                    b = paths(d, s)
                    i = read(b / "input.json")
                    assert (
                        i["source"] == source["parent"]
                        and meta == read(b / "verified.json")
                        and i["plan"] == meta["target"]
                    )
                    assert i["schedule"] == digest(b / "schedule.npz")
                    inputs.append(i)
                    receipt.append(meta)
                for step in (
                    [100, 1000, 1995, 2000] if stage == "U" else [state["step"]]
                ):
                    which = (
                        file
                        if step == state["step"]
                        else file.with_name(f"step{step}.pt")
                    )
                    obj = model if file == which else load(which, "cpu")[0]
                    dist = dict(
                        domain=d, seed=s, stage=stage, step=step, sha=digest(which)
                    )
                    params = group(obj)
                    for col, prefix in [
                        ("all", ""),
                        ("ar", "read.ar"),
                        ("encoder", "encoder."),
                        ("head", "head."),
                        ("read", "read."),
                    ]:
                        keys = [
                            n
                            for n in params
                            if n.startswith(prefix)
                            and not (col == "read" and n.startswith("read.ar"))
                        ]
                        diff = torch.cat([(params[k] - ref[k]).flatten() for k in keys])
                        dist[col + "_distance"] = float(diff.norm())
                    dynamics.append(dist)
                key = f"models/{s}/{name}.pt"
                export = ROOT / key
                export.parent.mkdir(exist_ok=True, parents=True)
                torch.save(
                    dict(
                        model_type="innovation_C",
                        model=state["model"],
                        stage=stage,
                        domain=d,
                        seed=s,
                        source=h,
                    ),
                    export,
                )
                z.write(export, key)
                rows.append(
                    dict(
                        seed=s,
                        stage=stage,
                        domain=d,
                        training=h,
                        path=key,
                        weight=digest(export),
                        original=str(file),
                        step=state["step"],
                        seconds=meta.get("seconds"),
                        config=meta.get("config"),
                        target=meta.get("target"),
                    )
                )
        write(TAB / "weights.json", rows)
        z.write(TAB / "weights.json", "weights.json")
        z.writestr(
            "MANIFEST.sha256",
            "".join(
                sha256(z.read(n)).hexdigest() + "  " + n + "\n" for n in z.namelist()
            ),
        )
    write(TAB / "training.json", receipt)
    write(TAB / "inputs.json", inputs)
    pd.DataFrame(curves).to_csv(TAB / "training.csv", index=False)
    pd.DataFrame(dynamics).to_csv(TAB / "updates.csv", index=False)
    pd.DataFrame(rows).to_csv(TAB / "models.csv", index=False)


def pollution():
    summaries = []
    for d in DOMAINS:
        for s in SEEDS:
            b = paths(d, s)
            a = read(b / "replay.json")
            assert a["control"] == digest(b / "controlled.npz")
            summaries.append(a)
    for name in ("movement", "controlled"):
        t = pd.concat(
            [pd.read_csv(paths(d, s) / (name + ".csv")) for d in DOMAINS for s in SEEDS]
        )
        assert len(t) == (150 if name == "movement" else 435)
        t.to_csv(TAB / (name + ".csv"), index=False)
    pd.DataFrame(summaries).to_csv(TAB / "replays.csv", index=False)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for action in sys.argv[1:]:
        if action == "wait":
            while not all(
                (paths(d, s) / "verified.json").exists() for s in SEEDS for d in DOMAINS
            ):
                time.sleep(15)
            export()
            print("weights ready", flush=True)
            while not all(
                (paths(d, s) / "replay.json").exists() for s in SEEDS for d in DOMAINS
            ):
                time.sleep(15)
            pollution()
            print("replay ready", flush=True)
            while not all(dest(*job).with_suffix(".json").exists() for job in jobs()):
                time.sleep(15)
            collect()
        else:
            {"collect": collect, "export": export, "pollution": pollution}[action]()
    print("DONE", flush=True)
