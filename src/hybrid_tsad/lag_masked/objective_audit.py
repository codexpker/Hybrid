"""Receipt checks for actual initial tensors and source/mixed/auxiliary exposure."""

from hashlib import sha256
import sys
import json
import numpy as np
import torch
from .objective_repeat import ROOT, SEEDS, TAGS, verify, inputs, read
from .correspondence_predict import OLD, ROOT as PRIOR
from .data import ROOT as W, Target, digest, write
from .model import mask_pair, evaluation_masks
from .innovation_model import Joint
from .engine import configure


def fingerprint(t):
    return sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def check_seed(seed):
    p = ROOT / str(seed) / "Z" if seed != 2025 else OLD / "real/D/source"
    initial = torch.load(p / "initial.pt", map_location="cpu", weights_only=True)
    assert initial["step"] == 0 and not initial["optimizer"]["state"]
    warm = W / "models" / str(seed) / "base/warm/selected.pt"
    meta = read(warm.with_name("done.json"))
    assert digest(warm) == meta["selected_sha"] and meta["seed"] == seed
    state = torch.load(warm, map_location="cpu", weights_only=True)["model"]
    assert all(torch.equal(v, initial["model"][k]) for k, v in state.items())
    configure(seed)
    net = Joint("D")
    assert all(
        torch.equal(v, initial["model"][k])
        for k, v in net.state_dict().items()
        if k not in state
    )

    def mask(rng):
        torch.manual_seed(rng)
        return fingerprint(mask_pair(4, 52, device="cuda"))

    plans = {
        k: digest(W / "plans" / f"{seed}_{k}_{n}_{c}.npz")
        for k, n, c in (("extend", 4000, 16), ("adapt", 2000, 8))
    }
    assert initial["plan"] == plans["extend"]
    return dict(
        seed=seed,
        warm=digest(warm),
        warm_step=meta["selected"],
        initial=digest(p / "initial.pt"),
        query_init=fingerprint(initial["model"]["read.query.weight"]),
        source_mask0=mask(seed * 100000),
        adapt_source_mask0=mask(seed * 1000000 + 1),
        evaluation_masks=fingerprint(evaluation_masks(52)),
        **plans,
    )


def check(final):
    inputs()
    receipt = [check_seed(s) for s in (2025, *SEEDS)]
    for k in (
        "warm",
        "query_init",
        "source_mask0",
        "adapt_source_mask0",
        "extend",
        "adapt",
    ):
        assert len({r[k] for r in receipt}) == 3
    assert len({r["evaluation_masks"] for r in receipt}) == 1
    write(ROOT / "initial.json", receipt)
    if not final:
        return
    target = Target("PSM").identity["plan"]
    pairs = read(PRIOR / "RelationS" / "done.json")["pairs"]
    assert target == read(PRIOR / "RelationU" / "done.json")["target"]
    jobs = []
    checks = []
    for iv in receipt:
        seed = iv["seed"]
        p = ROOT / str(seed)
        z = p / "Z" if seed != 2025 else OLD / "real/D/source"
        m = read(z / "done.json")
        curve = read(z / "curve.json")
        assert [v["step"] for v in curve] == list(range(0, 4001, 200))
        assert (
            m["plan"] == iv["extend"]
            and m["selected"] == min(curve, key=lambda v: v["select"])["step"]
        )
        assert m["selected_sha"] == digest(z / "selected.pt")
        jobs.append(
            dict(
                seed=seed,
                tag="Z",
                parent=iv["warm"],
                checkpoint=m["selected_sha"],
                plan=m["plan"],
                step=m["selected"],
                seconds=m["seconds"],
            )
        )
        config = read((p if seed != 2025 else PRIOR) / "real/fixed.json")
        for name in ("Generic", "Relation"):
            assert config["weight"][name] == np.median(
                [v[name + "_ratio"] for v in config["probes"]]
            )
        assert config["plan"] == iv["adapt"] and config["parent"] == m["selected_sha"]
        first = {}
        for tag in TAGS:
            base = tag.startswith("Base")
            u = tag.endswith("U")
            if seed == 2025:
                folder = (
                    OLD / "real/D" / ("U_PSM" if u else "S") if base else PRIOR / tag
                )
            else:
                folder = p / tag
                verify(p, tag)
            data = read(folder / "done.json")
            assert data["plan"] == iv["adapt"] and data["parent"] == m["selected_sha"]
            assert data["checkpoint"] == digest(folder / "final.pt")
            assert data["seed"] == seed
            if seed != 2025 or not base:
                assert data["pairs"] == ([] if base else pairs)
                assert data["target"] == (target if u else None)
                assert data["weight"] == config["weight"].get(tag[:-1], 0)
                assert data["scale"] == config["scale"]
            lines = [
                json.loads(v) for v in (folder / "curve.jsonl").read_text().splitlines()
            ]
            assert lines[0]["step"] == 1 and lines[-1]["step"] == 2000
            first[tag] = lines[0]
            jobs.append(
                dict(
                    seed=seed,
                    tag=tag,
                    parent=m["selected_sha"],
                    checkpoint=data["checkpoint"],
                    plan=data["plan"],
                    step=2000,
                    target=target if u else None,
                    aux=pairs if not base else None,
                    weight=config["weight"].get(tag[:-1], 0),
                    seconds=data["seconds"],
                )
            )
        for tag, row in first.items():
            vals = [row["source0"], row["source1"]]
            np.testing.assert_allclose(
                vals,
                [first["BaseS"][name] for name in ("source0", "source1")],
                atol=1e-6,
                rtol=1e-5,
            )
            if tag.endswith("U"):
                np.testing.assert_allclose(
                    row["target"], first["BaseU"]["target"], atol=1e-6, rtol=1e-5
                )
            if not tag.startswith("Base"):
                np.testing.assert_allclose(
                    row["aux"], first[tag[:-1] + "S"]["aux"], atol=1e-6, rtol=1e-5
                )
            checks.append(
                dict(
                    seed=seed,
                    tag=tag,
                    TEP=vals[0],
                    HAI=vals[1],
                    PSM=row.get("target"),
                    aux=row.get("aux"),
                    grad=row["grad"],
                )
            )
    write(ROOT / "first.json", checks)
    write(ROOT / "models.json", jobs)


def check_outlier():
    """Post-hoc review of the largest observed negative device contrast, no threshold selection."""
    import pandas as pd
    from functools import partial
    from sklearn.metrics import average_precision_score
    from .objective_repeat import ev, checkpoint

    task = "machine-3-10"
    results = []
    for seed in (2025, *SEEDS):
        folder = ROOT / str(seed)
        for tag in ["BaseS", "RelationS", "GenericS"]:
            kwargs = (
                {}
                if seed == 2025
                else dict(root_dir=folder, resolve=partial(checkpoint, folder))
            )
            start, stop, scores = ev.fetch(tag, task, "public", **kwargs)
            y = np.asarray(ev.labels(task)[start:stop]) > 0
            score = scores[:, 0]
            results.append(
                dict(
                    seed=seed,
                    tag=tag,
                    task=task,
                    start=start,
                    stop=stop,
                    positive_points=int(y.sum()),
                    AP=average_precision_score(y, score),
                    positive_p50=np.median(score[y]),
                    negative_p99=np.quantile(score[~y], 0.99),
                )
            )
    pd.DataFrame(results).to_csv(ROOT / "outlier.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1] == "outlier":
        check_outlier()
    elif sys.argv[1] in ("initial", "final"):
        check(sys.argv[1] == "final")
    else:
        raise ValueError(sys.argv[1])
