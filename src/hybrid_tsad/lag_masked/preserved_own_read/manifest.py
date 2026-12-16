"""Export metadata only. Check each optimizer, frozen group, function and independent reload."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import torch
from ..balanced_interaction.design import ARCHIVE, info, digest
from ..time_visibility.freeze import g
from .design import SEEDS, ARMS, ROOT, parent, active
from .run import Entry, infer
from .training import dn


def verify_backgrounds(dest):
    # Archive hashes also bind previous model outputs. Match the actual input
    # identities separately across every seed, arm and fixed stratum.
    rows = []
    for k in range(6):
        ids = set()
        for seed in SEEDS:
            for arm in ARMS:
                with np.load(Entry(seed, arm).controlled / f"{k}.npz") as z:
                    keys = sorted(
                        key for key in z.files if key.endswith(("_order", "_support"))
                    )
                    assert len(keys) == (12 if k < 2 else 10)
                    h = sha256()
                    for key in keys:
                        h.update(z[key].tobytes())
                        if key.endswith("_order"):
                            h.update(
                                z[key[:-6] + str(int(arm != "G-M0"))][..., 0].tobytes()
                            )
                    ids.add(h.hexdigest())
        (identity,) = ids
        rows.append(dict(k=k, support_order_truth_sha256=identity))
    pd.DataFrame(rows).to_csv(dest / "background_identity.csv", index=False)


def main():
    torch.set_num_threads(1)
    dest = ROOT / "meta"
    dest.mkdir(exist_ok=True)
    verify_backgrounds(dest)
    rows = {
        name: []
        for name in "parents training lambdas parameters probes curves preservation checks isolation reload".split()
    }
    for seed in SEEDS:
        ref = parent(ARCHIVE, seed)
        rows["parents"].append(ref)
        file = ROOT / "calibration" / f"{seed}.json"
        raw = info(file)
        assert digest(ref["path"]) == raw["parent"] == ref["checkpoint"]
        assert raw["weight"] == np.median([r["ratio"] for r in raw["probes"]])
        for r in raw["probes"]:
            rows["probes"].append(dict(seed=seed, **r))
        checks = raw["checks"]
        rows["checks"].append(
            dict(
                seed=seed,
                **{k: v for k, v in checks.items() if k not in ["N", "DN"]},
                **{
                    k + "_" + t: checks[k][t]
                    for k in ["N", "DN"]
                    for t in ["relative", "norm", "max", "loss_error"]
                },
            )
        )
        rows["lambdas"].append(
            dict(
                seed=seed,
                weight=raw["weight"],
                seconds=raw["seconds"],
                parent=raw["parent"],
                sha256=digest(file),
                code=raw["code"],
            )
        )
        if seed == 2025:
            rows["parameters"] = raw["params"]
        assert rows["parameters"] == raw["params"]
        original = torch.load(ref["path"], weights_only=True, map_location="cpu")[
            "model"
        ]
        for arm in ARMS:
            c = Entry(seed, arm)
            base = dict(arm=arm, seed=seed)
            for r in pd.read_csv(c.controlled / "checks.csv").to_dict("records"):
                rows["isolation"].append(dict(arm=arm, **r))
            key = digest(c.endpoint)
            with TemporaryDirectory() as tmp, np.load(c.controlled / "0.npz") as branch:
                x, order = g.batch(65000000, 1024, 0)
                np.testing.assert_array_equal(order, branch["weak_order"])
                path = Path(tmp) / "in.npy"
                np.save(path, np.asarray(x)[:3])
                y = Path(tmp) / "out.npz"
                infer(arm, c.endpoint, key, path, y, "cpu")
                expected = branch[f"weak{int(c.full)}"][0, :3, :, -1].mean(-1)
                with np.load(y) as result:
                    actual = result["official"]
                    np.testing.assert_allclose(expected, actual, atol=2e-5, rtol=2e-5)
                    error = float(abs(actual - expected).max())
            rows["reload"].append(
                dict(
                    **base, checkpoint=key, path=c.endpoint.as_posix(), cpu_error=error
                )
            )
            if arm in ARMS[:2]:
                continue
            loc = c.endpoint.parent
            doc = info(loc / "done.json")
            ck = torch.load(c.endpoint, weights_only=True, map_location="cpu")
            assert key == doc["checkpoint"] and doc["code"] == raw["code"]
            assert (
                doc["config"] == digest(file)
                and doc["weight"] == raw["weight"]
                and doc["parent"] == raw["parent"]
            )
            assert ck["step"] == doc["steps"] == 2000 and ck["condition"] == arm
            assert ck["plan"] == ref["plan"] and ck["stream"] == next(
                v["stream"]
                for v in dn.PLAN["parents"]
                if int(v["seed"]) == seed and v["kind"] == "real"
            )
            for k in [
                "weight",
                "condition",
                "parent",
                "config",
                "plan",
                "stream",
                "kind",
                "seed",
                "objective",
                "peer_information",
            ]:
                assert doc[k] == ck[k]
            opt = ck["optimizer"]
            assert {int(v["step"]) for v in opt["state"].values()} == {2000}
            (pg,) = opt["param_groups"]
            assert pg["lr"] == pg["weight_decay"] == 1e-4
            allowed = {p["name"] for p in raw["params"] if active(p["name"], arm)}
            assert len(pg["params"]) == len(allowed)
            for k, t in ck["model"].items():
                if k not in allowed:
                    assert torch.equal(original[k], t)
            assert digest(loc / "curve.jsonl") == doc["curve"]
            for line in (loc / "curve.jsonl").read_text().splitlines():
                r = json.loads(line)
                aux = r.pop("aux")
                rows["curves"].append(
                    dict(
                        **base,
                        **r,
                        **{
                            name + "_" + k: v[k]
                            for name, v in zip(("TEP", "HAI"), aux, strict=True)
                            for k in ("all", "edited", "peer", "share")
                        },
                    )
                )
            for r in info(loc / "checks.json"):
                assert r["before"] == r["after"]
                rows["preservation"].append(dict(**base, **r))
            rows["training"].append(
                dict(
                    arm=arm,
                    **doc,
                    cpu_error=error,
                    check_sha=digest(loc / "checks.json"),
                    clip_rate=doc["clipped"] / 2000,
                )
            )
    for name, v in rows.items():
        pd.DataFrame(v).to_csv(dest / (name + ".csv"), index=False)
    print(
        pd.DataFrame(rows["training"])[
            ["seed", "arm", "weight", "active", "seconds", "clip_rate", "cpu_error"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
