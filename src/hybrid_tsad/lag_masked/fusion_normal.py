"""Normal reference scores for fusion and SKAB inference on unchanged splits."""

import hashlib
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import engine
from .data import Target, digest, gather, tasks
from .fusion_bank import OUT, newmodel, params, reliability, setup
from .guided_real import calibration, model, source_blocks, target_blocks
from .guided_score import evaluation_masks, extract_fixed, score
from .guided_train import OUT as OLD

BASE = Path("results/lag_masked_range_restoration_v1")
REP = Path("results/lag_masked_range_confirmation_v1")
SK = Path("results/lag_masked_range_factor_v1/skab")
RAW = Path("tmp/range_factor12/data")


def original(task, stage):
    return REP if stage == "U" and task.startswith("machine") else BASE


def cpath(task, stage):
    return (
        original(task, stage)
        / "models"
        / ("2025" if original(task, stage) == REP else "")
        / "C"
        / ("U_" + task if stage == "U" else stage)
        / "final.pt"
    )


@lru_cache(12)
def net(tag, stage="Z", task=""):
    if tag == "C":
        if stage == "Z":
            return model("C", 2025, "Z", task)
        path = cpath(task, stage)
        assert (
            digest(path)
            == json.loads(path.with_name("done.json").read_text())["checkpoint"]
        )
        return engine.load(path)[0].eval(), digest(path)
    if tag in ("C26", "C27"):
        return model("C", 2000 + int(tag[-2:]), "Z", task)
    if tag in ("OLS", "Time"):
        return newmodel(tag)
    return model(tag, 2025, stage, task)


def calib(tag, stage="Z", task="", target=False):
    if tag in ("OLS", "Time"):
        path = params(tag, task if target else None)
    else:
        folder = OLD / "banks" / tag / "2025" / stage
        path = (
            folder / task / "normal.pt"
            if target
            else folder / (task if stage == "U" else "shared") / "source.pt"
        )
    d = torch.load(path, map_location="cuda", weights_only=False)
    assert d["network"] == net(tag, stage, task if stage == "U" else "")[1]
    return d["params"]


def split(task):
    if task == "source":
        x, e = list(source_blocks())[2]
        a, b = e[:252], e[252:]
    elif task == "SKAB":
        x, e = list(skblocks())[2]
        a, b = e[e < len(x) - len(x) // 6], e[e >= len(x) - len(x) // 6 + 191]
    else:
        x, e = list(target_blocks(Target(task)))[2]
        cut = (e[0] - 191 + e[-1]) // 2
        a, b = e[e < cut], e[e >= cut + 191]
    assert len(a) > 32 and len(b) > 32 and a[-1] + 192 <= b[0]
    return x, np.r_[a, b], len(a)


def skdata(file):
    frame = pd.read_csv(SK / "scaling.csv", index_col=0)
    path = RAW / file
    assert (
        hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        == pd.read_csv(SK / "files.csv").set_index("file").loc[file, "sha256_lf"]
    )
    return (
        (
            pd.read_csv(path, sep=";", usecols=list(frame.index))[frame.index]
            - frame["mean"]
        )
        / frame["std"]
    ).to_numpy(np.float32)


def skblocks():
    x = skdata("anomaly-free/anomaly-free.csv")[:8833]
    for a in np.array_split(np.arange(len(x)), 3):
        yield x, np.linspace(a[0] + 191, a[-1], 512, dtype=int)


def skcal(tag):
    p = OUT / "SKAB" / (tag + ".pt")
    m, sha = net(tag)
    return calibration(m, skblocks(), p, sha)["params"]


@torch.no_grad()
def forward(x, tag, pars=(), stage="Z", task=""):
    m, _ = net(tag, stage, task if stage == "U" else "")
    if tag in ("C26", "C27", "C") and not pars:
        return {tag: m.score(x)}
    data = extract_fixed(x, m, evaluation_masks(x.shape[-1], "cuda"))[0]
    result = {tag: data[-1].mean(-1)}
    if tag == "C":
        result["abs"] = data[2].mean(-1)
        result["R"] = reliability(data[1])
    for suffix, p in pars:
        result[tag + suffix] = score(data, p)[0][:, -1].amax(-1)
    return result


def panel(x, e, entries, bs=32):
    rows = {}
    for i in range(0, len(e), bs):
        w = gather(x, e[i : i + bs])
        for item in entries:
            for k, a in forward(w, *item).items():
                rows.setdefault(k, []).append(a)
    out = {k: torch.cat(v).cpu().numpy() for k, v in rows.items()}
    assert all(np.isfinite(v).all() and len(v) == len(e) for v in out.values())
    return out


def save(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".temp.npz")
    np.savez_compressed(tmp, **values)
    tmp.replace(path)


@torch.no_grad()
def normal(task, clock=False, stage="Z", key=""):
    folder = OUT / ("ref_time" if clock else "ref")
    path = folder / ((task if stage == "Z" else stage + key) + ".npz")
    if path.exists():
        return
    x, e, n = split(task)
    entries = []
    tags = (
        ["Time"]
        if clock
        else (["C", "C26", "C27", "B1", "B2", "OLS"] if stage == "Z" else ["C", "B2"])
    )
    for tag in tags:
        pars = []
        if tag not in ("C26", "C27") and (stage == "Z" or tag == "B2"):
            p = (
                skcal(tag)
                if task == "SKAB"
                else calib(
                    tag, stage, task if task != "source" else key, task != "source"
                )
            )
            pars.append(("_a2", p))
        entries.append((tag, pars, stage, key))
    now = time.monotonic()
    vals = panel(x, e, entries)
    save(path, dict(n=n, ends=e, **vals))
    print(path, time.monotonic() - now, flush=True)


@torch.no_grad()
def skab(clock):
    entries = []
    for tag in ["Time"] if clock else ["C", "B1", "B2", "OLS", "C26", "C27"]:
        ps = (
            []
            if tag.startswith("C2")
            else [("_a2", calib(tag)), ("_target", skcal(tag))]
        )
        entries.append((tag, ps))
    for row in pd.read_csv(SK / "segments.csv").itertuples():
        if not row.scored:
            continue
        path = OUT / ("sk_time" if clock else "sk") / f"{row.segment}.npz"
        if not path.exists():
            vals = panel(
                skdata(row.file)[row.start : row.stop],
                np.arange(191, row.rows),
                entries,
            )
            if not clock:
                with np.load(SK / "C_2025.npz") as old:
                    np.testing.assert_allclose(
                        vals["C"], old[str(row.segment)], rtol=2e-5, atol=2e-5
                    )
                    vals["C"] = old[str(row.segment)]
            save(path, vals)
            print(path, flush=True)


if __name__ == "__main__":
    setup(2025)
    job = sys.argv[1]
    if job == "adapt":
        normal("source", False, "S")
        for task in tasks():
            normal("source", False, "U", task)
    elif job == "sk":
        normal("SKAB")
        skab(False)
    elif job == "time":
        # Other workers may still be starting or scoring the larger domains.
        # Use the same atomic cache writer and identical untrimmed model.
        m, sha = newmodel("Time")
        with torch.no_grad():
            calibration(m, source_blocks(), params("Time"), sha)
        normal("source", True)
        normal("SKAB", True)
        skab(True)
        for task in tasks():
            with torch.no_grad():
                calibration(m, target_blocks(Target(task)), params("Time", task), sha)
            normal(task, True)
    elif job == "base":
        normal("source")
        for task in tasks():
            while not (OUT / "OLS" / task / "cal.pt").exists():
                time.sleep(3)
            normal(task)
