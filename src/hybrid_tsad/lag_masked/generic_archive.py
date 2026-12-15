"""Verify common inputs, measure the deployed functions and export private inference states."""

from pathlib import Path
import json
import sys
import time
from hashlib import sha256
from zipfile import ZipFile, ZIP_DEFLATED
import torch
import numpy as np
from .generic_structure import (
    ROOT,
    SEEDS,
    CELLS,
    get,
    location,
    read,
    digest,
    write,
    pred,
    it,
)
from .data import Source
from . import generic_mechanism as gm


def lines(p):
    return [json.loads(s) for s in p.read_text().splitlines()]


def identities():
    rows = []
    curves = []
    configs = []
    for kind, seeds in [("real", SEEDS), ("syn", [2025])]:
        for seed in seeds:
            ref = location(kind, "FrFT", seed, "Z").parent
            if kind == "real":
                w = it.E.model_path(seed, "base", "warm") / "selected.pt"
                warm = digest(w)
                assert warm == read(w.with_name("done.json"))["selected_sha"]
                shared = torch.load(
                    ref / "initial.pt", weights_only=False, map_location="cpu"
                )
            else:
                warm = it.old.SHA[seed]
            for name in CELLS:
                for stage in ("Z", "G"):
                    path = location(kind, name, seed, stage)
                    m, identity = get(kind, name, seed, stage)
                    model = torch.load(path, map_location="cpu", weights_only=False)
                    row = dict(
                        kind=kind,
                        mode=name,
                        seed=seed,
                        stage=stage,
                        checkpoint=identity,
                        path=str(path),
                        reused=not path.is_relative_to(ROOT),
                        step=model["step"],
                        model_type=m.model_type,
                        parameters=sum(t.numel() for t in m.parameters()),
                        code=model.get("code"),
                    )
                    if stage == "Z":
                        if kind == "real":
                            initial = path.with_name("initial.pt")
                            state = torch.load(
                                initial, map_location="cpu", weights_only=False
                            )
                            assert (
                                state["step"] == 0 and not state["optimizer"]["state"]
                            )
                            assert all(
                                torch.equal(v, shared["model"][k])
                                for k, v in state["model"].items()
                            )
                            r = read(path.with_name("done.json"))
                            assert (
                                r["plan"] == shared["plan"] == state["plan"]
                                and digest(Path(r["parent"])) == warm
                            )
                            curve = read(path.with_name("curve.json"))
                            row.update(plan=r["plan"], initial=digest(initial))
                            risk = "select"
                        else:
                            curve = lines(path.with_name("curve.jsonl"))
                            row.update(plan="interval_relation/2025")
                            risk = "risk"
                        assert [v["step"] for v in curve] == list(range(0, 4001, 200))
                        assert (
                            min(curve, key=lambda v: v[risk])["step"] == model["step"]
                        )
                        row.update(parent=warm, seconds=curve[-1]["seconds"])
                    else:
                        meta = read(path.with_name("done.json"))
                        cfg = path.parents[1] / kind / "fixed.json"
                        assert meta["config"] == digest(cfg) and model["step"] == 2000
                        info = read(cfg)
                        assert meta["weight"] == info["weight"]["Generic"] > 0
                        assert np.isclose(
                            meta["weight"],
                            np.median([v["Generic_ratio"] for v in info["probes"]]),
                        )
                        assert (
                            meta["scale"] == info["scale"]
                            and info["parent"] == meta["parent"]
                        )
                        assert meta["target"] is None and meta["pairs"] == [
                            digest(pred.ROOT / kind / f"fit{j}.npz")
                            for j in range(2 if kind == "real" else 1)
                        ]
                        assert len(model["optimizer"]["state"]) > 0
                        curve = lines(path.with_name("curve.jsonl"))
                        assert [r["step"] for r in curve] == [1, *range(100, 2001, 100)]
                        configs.append(dict(kind=kind, seed=seed, mode=name, **info))
                        row.update(
                            **{
                                k: meta[k]
                                for k in (
                                    "parent",
                                    "plan",
                                    "pairs",
                                    "weight",
                                    "scale",
                                    "seconds",
                                    "config",
                                )
                            }
                        )
                    curves.append(
                        dict(
                            kind=kind, mode=name, seed=seed, stage=stage, history=curve
                        )
                    )
                    rows.append(row)
                    print(kind, seed, name, stage, identity, flush=True)
            assert len(set(v["plan"] for v in rows[-6:] if v["stage"] == "G")) == 1
    assert sum(not row["reused"] for row in rows) == 15
    for tag in ("SynBase", "SynRelation"):
        old = read(pred.ROOT / tag / "done.json")
        assert old["parent"] == rows[-1]["parent"] and old["plan"] == rows[-1]["plan"]
        if tag == "SynRelation":
            assert old["pairs"] == rows[-1]["pairs"]
        np.testing.assert_allclose(old["scale"], rows[-1]["scale"], rtol=1.0e-5)
    write(ROOT / "tables/models.json", rows)
    write(ROOT / "tables/fits.json", configs)
    write(ROOT / "tables/curves.json", curves)


@torch.no_grad()
def benchmark():
    torch.set_num_threads(1)
    src = Source()
    perf = []
    risk = []
    for seed in SEEDS:
        models = {}
        for name in CELLS:
            for stage in ("Z", "G"):
                m, identity = get("real", name, seed, stage)
                for i, label in enumerate(("TEP", "HAI")):
                    panel = src.panel("select", i)
                    result = it.select(m, src, panel, i)
                    risk.append(
                        dict(
                            seed=seed,
                            mode=name,
                            stage=stage,
                            domain=label,
                            n=len(panel),
                            native=float(result[0]),
                            mse=float(result[1]),
                            patch=float(result[2]),
                        )
                    )
                    if stage == "Z":
                        v = read(
                            location("real", name, seed, stage).with_name("curve.json")
                        )
                        np.testing.assert_allclose(
                            min(v, key=lambda r: r["select"])[label + "_mse"],
                            result[1],
                            atol=2e-6,
                            rtol=2e-5,
                        )
                if stage == "G":
                    models[name] = m
        for n in (1, 96):
            for c in (25, 31, 38, 8):
                x = torch.randn(
                    n,
                    192,
                    c,
                    device="cuda",
                    generator=torch.Generator(device="cuda").manual_seed(49001),
                )
                masks = pred.evaluation_masks(c, x.device)
                for j in range(3):
                    name = tuple(CELLS)[(j + seed) % 3]
                    m = models[name]

                    def call():
                        return pred.predict(m, x, masks=masks)

                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        for _ in range(5):
                            call()
                    torch.cuda.current_stream().wait_stream(stream)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        result = call()
                    graph.replay()
                    err = pred.validate(result, pred.predict(m, x, pred.full, masks))
                    for _ in range(10):
                        graph.replay()
                    torch.cuda.synchronize()
                    times = []
                    for _ in range(5):
                        start = time.perf_counter()
                        for _ in range(20):
                            graph.replay()
                        torch.cuda.synchronize()
                        times.append((time.perf_counter() - start) * 50)
                    ms = float(np.median(times))
                    perf.append(
                        dict(
                            seed=seed,
                            mode=name,
                            channels=c,
                            batch=n,
                            hardware=torch.cuda.get_device_name(),
                            ms=ms,
                            windows_s=1000 * n / ms,
                            check=err,
                            blocks=times,
                        )
                    )
                    del result, graph
    write(ROOT / "tables/performance.json", perf)
    write(ROOT / "tables/normal.json", risk)


def archive():
    here = Path(__file__).parent
    manifests = []
    with ZipFile(ROOT / "Inference.zip", "w", compression=ZIP_DEFLATED) as z:
        for name in [
            "__init__",
            "model",
            "innovation_model",
            "guided_model",
            "correspondence_predict",
        ]:
            z.write(here / (name + ".py"), "src/hybrid_tsad/lag_masked/" + name + ".py")
        for file in (here / "vendor").iterdir():
            if file.is_file() and file.suffix != ".pyc":
                z.write(file, "src/hybrid_tsad/lag_masked/vendor/" + file.name)
        for r in read(ROOT / "tables/models.json"):
            mode, stage, seed, kind = r["mode"], r["stage"], r["seed"], r["kind"]
            path = location(kind, mode, seed, stage)
            sha = digest(path)
            assert sha == r["checkpoint"]
            ck = torch.load(path, map_location="cpu", weights_only=False)
            dest = Path("models") / kind / str(seed) / (mode + "-" + stage + ".pt")
            out = ROOT / dest
            out.parent.mkdir(exist_ok=True, parents=True)
            torch.save(
                dict(
                    model=ck["model"],
                    model_type=r["model_type"],
                    source=sha,
                    seed=seed,
                    mode=mode,
                    kind=kind,
                    stage=stage,
                ),
                out,
            )
            z.write(out, dest.as_posix())
            manifests.append(
                dict(
                    path=dest.as_posix(),
                    training=sha,
                    weight=digest(out),
                    model_type=r["model_type"],
                )
            )
            if kind == "syn" and stage == "G":
                z.write(gm.base(mode) / "calibration.pt", "calibration/" + mode + ".pt")
        write(ROOT / "tables/weights.json", manifests)
        z.write(ROOT / "tables/weights.json", "weights.json")
        z.writestr(
            "README.md",
            """# Independent endpoint scoring

Set PYTHONPATH=src in this directory. Install PyTorch, NumPy and torch-frft. Input is the original standardized float32 [N,192,C] array, same channel order and scaling as training. Run

    python -m hybrid_tsad.lag_masked.correspondence_predict infer models/real/2025/Time-G.pt windows.npy scores.npy cpu

Use column zero for the official five-mask endpoint score. The last two columns are own and joint pure residual diagnostics. The syn and real models have distinct parents. Time corresponds to historical innovation_C and FrFT to innovation_D. The optional syn calibrations are for the separate A2 diagnostic in the research code. Only load trusted files.
""",
        )
        z.writestr(
            "MANIFEST.sha256",
            "".join(
                sha256(z.read(n)).hexdigest() + "  " + n + "\n" for n in z.namelist()
            ),
        )


if __name__ == "__main__":
    (ROOT / "tables").mkdir(exist_ok=True, parents=True)
    for job in sys.argv[1:]:
        {"audit": identities, "benchmark": benchmark, "export": archive}[job]()
