"""Supply the Time parent to the original continuation. No new training loop."""

from pathlib import Path
import argparse
import os
import json
import numpy as np
import torch
from .. import generic_structure as gs, correspondence_train as tr
from ..data import Source, write
from .design import (
    ROOT,
    IR,
    TABLES,
    PROTOCOL,
    MAPPING,
    Cell,
    cells,
    digest,
    info,
    put,
    records,
    read,
)

ARCHIVE = Path(os.environ.get("ATTR_DOC", IR))


def previous():
    g = records(ARCHIVE / "generic_structure/models.csv")
    z = {(r["kind"], r["mode"], int(r["seed"])): r for r in g if r["stage"] == "Z"}
    trained = {
        (r["kind"], r["mode"], int(r["seed"]), "Generic"): r
        for r in g
        if r["stage"] == "G"
    }
    for file, kind, tag in [
        ("correspondence/repeat/models.csv", "real", "BaseS"),
        ("correspondence/training.csv", "syn", "SynBase"),
    ]:
        for r in records(ARCHIVE / file):
            if r["tag"] == tag:
                trained[kind, "FrFT", int(r["seed"]), "Base"] = r
    return z, trained


def load_cpu(path):
    return torch.load(path, weights_only=False, map_location="cpu")


def first(path):
    return json.loads(read(path.parent / "curve.jsonl").splitlines()[0])


def audit(done=False):
    z, old = previous()
    rows = []
    for c in cells():
        key = c.kind, c.rep, c.seed
        p = gs.location(*key, "Z")
        parent = digest(p)
        assert str(p) == z[key]["path"] and parent == z[key]["checkpoint"]
        zp = load_cpu(p)
        assert zp["step"] == int(z[key]["step"])
        run = "innovation_" + MAPPING[c.rep]
        g = old[*key, "Generic"]
        plan = g["plan"]
        assert (
            plan
            == old[c.kind, "FrFT", c.seed, "Base"]["plan"]
            == old[c.kind, "Time", c.seed, "Generic"]["plan"]
        )
        assert parent == g["parent"]
        if c.kind == "real":
            planfile = (
                Path("results/lag_masked_v1/plans") / f"{c.seed}_adapt_2000_8.npz"
            )
            assert digest(planfile) == plan
            assert zp["model_type"] == run
        else:
            assert plan == PROTOCOL["syn_flow"]
        f = c.endpoint
        entry = dict(
            kind=c.kind,
            representation=c.rep,
            objective=c.objective,
            seed=c.seed,
            parent_path=p.as_posix(),
            parent_sha=parent,
            parent_step=zp["step"],
            path=f.as_posix(),
            sha256="",
            status="new" if c.new else "reused",
            steps=2000,
            model_type=run,
            plan=plan,
            mask=PROTOCOL["normal_mask"],
            optimizer="AdamW(1e-4,wd=1e-4), clip=1, micro=4, fresh",
            mode="eval+autograd",
            weight=0.0,
            code="",
            config="",
            seconds="",
            peak_bytes="",
            first_normal_diff="",
        )
        if not c.new or done:
            r = info(f.with_name("done.json"))
            a = load_cpu(f)
            assert (
                r["checkpoint"] == digest(f)
                and r["parent"] == parent
                and r["plan"] == plan
            )
            assert a["model_type"] == run and a["step"] == 2000 and r["seed"] == c.seed
            if not c.new:
                expected = old[*key, c.objective]
                assert r["checkpoint"] == expected["checkpoint"]
                assert np.isclose(r.get("weight", 0), float(expected["weight"]))
                if expected.get("code"):
                    assert a["code"] == expected["code"]
            assert (r.get("weight", 0) > 0) == (c.objective == "Generic")
            if "config" in r:
                cfg = c.work / c.kind / "fixed.json"
                assert r["config"] == digest(cfg) and info(cfg)["parent"] == parent
                if c.objective == "Generic":
                    assert info(cfg)["weight"]["Generic"] == r["weight"]
            opt = a["optimizer"]
            settings = opt["param_groups"][0]
            assert (
                settings["lr"],
                settings["weight_decay"],
                settings["betas"],
                settings["eps"],
            ) == (1e-4, 1e-4, (0.9, 0.999), 1e-8)
            assert opt["state"] and all(
                int(q["step"]) == 2000 for q in opt["state"].values()
            )
            assert all(torch.isfinite(w).all() for w in a["model"].values())
            b = first(f)
            h = first(c.with_objective("Generic").endpoint)
            losses = ["source0", "source1"] if c.kind == "real" else ["normal"]
            np.testing.assert_allclose(
                [b[k] for k in losses], [h[k] for k in losses], rtol=1e-5, atol=1e-6
            )
            assert ("aux" in b) == (c.objective == "Generic")
            entry.update(
                sha256=r["checkpoint"],
                weight=r.get("weight", 0),
                code=a["code"],
                config=r.get("config", ""),
                seconds=r["seconds"],
                peak_bytes=r.get("peak", ""),
                first_normal_diff=max(abs(b[k] - h[k]) for k in losses),
            )
        else:
            assert not f.exists(), f
        rows.append(entry)
    if not done:
        assert not (ROOT / "planned.csv").exists()
        write(ROOT / "config.json", PROTOCOL)
        put(ROOT / "planned.csv", rows)
    else:
        plan = records(ROOT / "planned.csv")
        for row, prev in zip(rows, plan, strict=True):
            for k in [
                "parent_sha",
                "path",
                "plan",
                "seed",
                "mask",
                "objective",
                "model_type",
            ]:
                assert str(row[k]) == prev[k]
        put(TABLES / "assets.csv", rows)
    print(
        "assets",
        len(rows),
        "new",
        sum(r["status"] == "new" for r in rows),
        "verified",
        sum(bool(r["sha256"]) for r in rows),
        flush=True,
    )


def init(kind, seed, root):
    c = Cell(kind, "Time", seed, "Base")
    assert c.work == root
    tr.E.configure(44000 + seed)
    net, sha = gs.get(kind, c.rep, seed, "Z")
    assert net.cell == "C" and net.model_type == "innovation_C"
    assert (
        not any(layer.training for layer in net.modules()) and torch.is_grad_enabled()
    )
    return net, sha


def probe(c):
    archived = c.with_objective("Generic")
    original = archived.work / c.kind / "fixed.json"
    meta = info(archived.endpoint.with_name("done.json"))
    assert digest(original) == meta["config"]
    cfg = info(original)
    m, sha = init(c.kind, c.seed, c.work)
    assert sha == meta["parent"] == cfg["parent"]
    assert "Base" not in cfg["weight"]
    source = None
    if c.kind == "real":
        src = Source()
        plan, key = src.schedule(c.seed, "adapt", 2000, 8)
        assert key == cfg["plan"] == meta["plan"]
        source = (src, plan)
    opt = tr.optimizer(m)
    assert not opt.state and all(v.requires_grad for v in m.parameters())
    values = tr.native(m, source, None, 0, c.seed)
    original_row = first(archived.endpoint)
    for k, x in values.items():
        np.testing.assert_allclose(x, original_row[k], atol=1e-6, rtol=1e-5)
    norm = tr.vectors(m, True).norm().item()
    np.testing.assert_allclose(norm, cfg["probes"][0]["normal"], atol=1e-6, rtol=1e-5)
    assert m.read.ar.weight.grad.norm().item() > 0
    assert m.read.guide.grad.norm().item() > 0
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
    before = tr.vectors(m)
    opt.step()
    step_norm = (tr.vectors(m) - before).norm().item()
    np.testing.assert_allclose(
        step_norm, cfg["effects"][0]["step"], atol=2e-6, rtol=1e-4
    )
    assert step_norm > 0
    # No state is re-used from this disposable probe.
    f = c.work / c.kind / "fixed.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        f.write_bytes(original.read_bytes())
    assert digest(f) == meta["config"]
    row = dict(
        name=c.name,
        plan=cfg["plan"],
        parent=sha,
        first=values,
        reference={k: original_row[k] for k in values},
        grad=norm,
        reference_grad=cfg["probes"][0]["normal"],
        step_norm=step_norm,
        code=tr.E.CODE_SHA,
    )
    write(c.work / "probe.json", row)
    print("ready", row, flush=True)


def run(c):
    assert info(ROOT / "config.json") == PROTOCOL and c.new
    assert not c.endpoint.parent.exists(), c.endpoint
    assert any(
        r["path"] == c.endpoint.as_posix() and r["status"] == "new"
        for r in records(ROOT / "planned.csv")
    )
    probe(c)
    tr.run(c.tag, c.seed, c.work, init=init)
    meta = info(c.endpoint.with_name("done.json"))
    assert meta["weight"] == 0 and meta["target"] is None and not meta["pairs"]
    assert meta["checkpoint"] == digest(c.endpoint)
    print("sealed", c.name, meta["checkpoint"], flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("action", choices=["plan", "run", "seal"])
    args.add_argument("kind", nargs="?")
    args.add_argument("seed", type=int, nargs="?")
    a = args.parse_args()
    if a.action == "run":
        run(Cell(a.kind, "Time", a.seed, "Base"))
    else:
        audit(a.action == "seal")
