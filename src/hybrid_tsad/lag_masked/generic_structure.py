"""Matched Own, time and fractional arms. No target training."""

import json
from pathlib import Path
import sys
import torch
from . import (
    innovation_train as it,
    correspondence_train as tr,
    correspondence_predict as pred,
)
from .objective_source import ROOT as REP
from .objective_repeat import inputs, read
from .data import digest, write
from .range_confirmation import ConfirmationRun
from .model import evaluation_masks

ROOT = Path("results/lag_masked_generic_structure_v1")
CELLS = {"Own": "Own", "Time": "C", "FrFT": "D"}
SEEDS = (2025, 2026, 2027)


def folder(kind, name, seed):
    assert seed in SEEDS and name in CELLS and kind in ("real", "syn")
    assert kind == "real" or seed == 2025
    return ROOT / kind / name / str(seed)


def location(kind, name, seed, stage):
    work = folder(kind, name, seed)
    if stage == "Z":
        if kind == "syn":
            return (
                it.OUT / "syn" / CELLS[name] / str(seed)
                if name != "Own"
                else work / "Z" / str(seed)
            ) / "selected.pt"
        if name == "FrFT" or (name == "Time" and seed == 2025):
            return (
                it.OUT / "real" / CELLS[name] / "source"
                if seed == 2025
                else REP / str(seed) / "Z"
            ) / "selected.pt"
        return work / "Z" / "selected.pt"
    assert stage == "G"
    if name == "FrFT" and kind == "real":
        work = pred.ROOT if seed == 2025 else REP / str(seed)
    return work / ("GenericS" if kind == "real" else "SynGeneric") / "final.pt"


def get(kind, name, seed, stage):
    path = location(kind, name, seed, stage)
    sha = digest(path)
    cell = CELLS[name]
    if kind == "syn" and stage == "Z":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        assert ck["parent"] == it.old.SHA[seed] and ck["seed"] == seed
        if cell in ("C", "D"):
            assert (
                sha
                == {
                    "C": "d52bd3dabbf9648d0a59aac831ad68cdf547456ac82acd0d6729d8e760e8ba0f",
                    "D": "f4d0bb0e0d676c8a90d6944a67481996e09dc4734cc7eeac4c533d773e8f8c0d",
                }[cell]
            )
        else:
            assert ck["model_type"] == "innovation_Own"
        m = it.Joint(cell)
        m.load_state_dict(ck["model"])
        return m.cuda().eval(), sha
    meta = read(path.parent / "done.json")
    if stage == "Z":
        assert (
            meta["arm"] == cell
            and meta["selected_sha"] == sha
            and meta["seed"] == seed
            and meta["steps"] == 4000
        )
    else:
        assert meta["parent"] == digest(location(kind, name, seed, "Z"))
        assert meta["checkpoint"] == sha and meta["seed"] == seed
    m, ck = it.load(path)
    assert m.cell == cell and (stage == "Z" or ck["step"] == 2000)
    return m, sha


def source(kind, name, seed):
    work = folder(kind, name, seed)
    dest = work / "Z"
    assert location(kind, name, seed, "Z").is_relative_to(dest)
    if kind == "real":

        class Run(it.Run):
            @staticmethod
            def endpoint(cell, stage, task=None):
                assert stage == "source" and cell == CELLS[name]
                return dest

        if seed != 2025:
            Run.verify_warm = staticmethod(ConfirmationRun(seed).verify_warm)
        it.E.source_loss = it.select
        it.E.train_source(seed, CELLS[name], experiment=Run)
    else:

        def own(root, seed):
            net = it.Joint("Own").cuda().eval()
            shared = {
                k: v
                for k, v in it.frozen(root, seed).state_dict().items()
                if not k.startswith("read.")
            }
            result = net.load_state_dict(shared, strict=False)
            assert not result.unexpected_keys and set(result.missing_keys) == {
                "read.ar.weight",
                "read.offset",
            }
            return net

        it.old.source = own
        it.old.train(Path("results"), dest, seed)


def continuation(kind, name, seed):
    work = folder(kind, name, seed)
    assert location(kind, name, seed, "G").is_relative_to(work)
    inputs()
    path = pred.ROOT / kind / "fit0.npz"
    assert digest(path) == read(path.with_suffix(".json"))["sha"]

    def init(which, s, root):
        assert (which, s, root) == (kind, seed, work)
        it.E.configure(44000 + s)
        return get(kind, name, s, "Z")

    work.mkdir(exist_ok=True, parents=True)
    if not (work / kind / "fixed.json").exists():
        tr.calibrate(kind, seed, work, init=init)
    tr.run("GenericS" if kind == "real" else "SynGeneric", seed, work, init=init)


def check():
    inputs()
    it.E.configure(2025)
    a, _, b = next(tr.pools("real", 2)[0])
    x = torch.tensor(a, device="cuda")
    y = torch.tensor(b, device="cuda")
    z = torch.cat([x.flatten(0, 1), y.flatten(0, 1)])
    rows = []
    for name, cell in CELLS.items():
        # Probe trained read weights so the fast path cannot pass by a zero increment.
        m, sha = get("real", "Time" if name == "Time" else "FrFT", 2025, "Z")
        if name == "Own":
            o = it.Joint("Own").cuda().eval()
            o.load_state_dict({k: m.state_dict()[k] for k in o.state_dict()})
            m = o
        masks = evaluation_masks(z.size(-1), "cuda")
        with torch.no_grad():
            e = pred.validate(pred.predict(m, z), pred.predict(m, z, pred.full))
            if name == "Own":
                zm = z.clone()
                zm[:, :, 1:] += torch.randn_like(zm[:, :, 1:])
                h = masks[0].expand(len(z), -1, -1)
                for fn in (lambda u: m.view(u, h)[0], lambda u: pred.last(m, u, h)[0]):
                    assert torch.equal(fn(z)[:, 0], fn(zm)[:, 0])
        errors = []
        for i, h in enumerate(masks):
            m.zero_grad(set_to_none=True)
            s = pred.full(m, z, h.expand(len(z), -1, -1))[0]
            loss = torch.nn.functional.softplus(
                1 + (s[:4, None] - s[None, 4:]) / 0.5
            ).mean()
            loss.backward()
            v = tr.vectors(m, True)
            m.zero_grad(set_to_none=True)
            fast = tr.auxiliary(m, x, y, i, 0.5)[0]
            fast.backward()
            pred.validate(loss, fast)
            diff = float((v - tr.vectors(m, True)).norm() / v.norm())
            assert diff < 1e-4 and m.read.ar.weight.grad.norm() > 0
            errors.append(diff)
        rows.append(
            dict(
                mode=name,
                probe=sha,
                params=sum(p.numel() for p in m.parameters()),
                score_error=e,
                gradient_relative=errors,
                ar_grad=float(m.read.ar.weight.grad.norm()),
                own_isolation=name == "Own",
            )
        )
    print(json.dumps(rows))
    write(ROOT / "check.json", rows)


if __name__ == "__main__":
    action, *args = sys.argv[1:]
    if action == "check":
        check()
    else:
        kind, name, s = args
        assert (ROOT / "check.json").is_file()
        {
            "source": source,
            "generic": continuation,
            "score": lambda k, n, i: pred.run(
                "Z" if k == "Z" else "GenericS",
                0,
                0,
                root_dir=folder("real", n, i),
                model_path=location("real", n, i, k),
            ),
        }[action](kind, name, int(s))
