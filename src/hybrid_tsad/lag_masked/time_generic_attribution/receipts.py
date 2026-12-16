"""Use actual archived endpoints, reproduce sparse frozen scores and retain training diagnostics."""

import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from .banks import get, key
from .design import cells, digest, info, put, read, records, ROOT, TABLES, OLD
from .score import infer


def test_inputs():
    from ..data import INPUT
    from ..interval_relation import batch

    data = INPUT / "PSM"
    signals = np.load(data / "numeric.npy", mmap_mode="r")
    meta = info(data / "identity.json")
    reference = info(OLD / "banks/D/Z/PSM.json")
    assert reference["input"] == meta["numeric"] == digest(data / "numeric.npy")
    a, b = reference["panels"]["public"]
    ends = np.array([a, (a + b) // 2, b - 1])
    x = signals[ends[:, None] - meta["origin"] + np.arange(-191, 1)]
    return reference, ends, x, batch(65000000, 3, 0)


def main():
    torch.set_num_threads(1)
    ref, ends, psm, (synth, order) = test_inputs()
    synth_index = {
        (r["representation"], r["objective"]): r
        for r in records(TABLES / "synthetic_banks.csv")
        if int(r["lag"]) == 4 and float(r["noise"]) == 0.04
    }
    identity = []
    curves = []
    checks = []
    for c in cells():
        weight = c.endpoint
        sha = digest(weight)
        assert sha == info(weight.with_name("done.json"))["checkpoint"]
        keys = dict(kind=c.kind, **key(c))
        if c.kind == "real":
            x = psm
            idx = ends - ref["panels"]["public"][0]
            truth = get(c, "PSM", ref, True)[0]["public"][idx, :3]
            sample = "PSM public first, middle, last"
        else:
            x = synth
            rec = synth_index[c.rep, c.objective]
            assert rec["model"] == sha and digest(rec["base"]) == rec["sha256"]
            with np.load(rec["base"]) as s:
                np.testing.assert_array_equal(order, s["confirm_order"][:3])
                truth = s["confirm"][0, :3, 0, :].mean(-1, keepdims=True)
            sample = "normal confirm 65000000..65000002"
        with tempfile.TemporaryDirectory() as t:
            input_file = Path(t) / "in.npy"
            result = Path(t) / "out.npz"
            np.save(input_file, x.astype("float32"))
            infer(weight, sha, input_file, result, "cpu", 3)
            with np.load(result, allow_pickle=False) as saved:
                assert saved["checkpoint"] == sha
                raw = np.stack(
                    [saved[k] for k in ("official", "own", "joint")], axis=-1
                )
            np.testing.assert_allclose(
                raw[:, : truth.shape[1]], truth, atol=2e-5, rtol=2e-5
            )
            err = np.max(np.abs(raw[:, : truth.shape[1]] - truth))
        identity.append(
            dict(
                **keys,
                path=weight.as_posix(),
                sha256=sha,
                device="cpu",
                sample=sample,
                windows=len(x),
                columns=truth.shape[1],
                max_abs_error=err,
            )
        )
        log = weight.with_name("curve.jsonl")
        points = [json.loads(s) for s in read(log).splitlines()]
        assert [r["step"] for r in points] == [1, *range(100, 2001, 100)]
        for r in points:
            aux = r.get("aux", [])
            assert bool(aux) == (c.objective == "Generic")
            curves.append(
                dict(
                    **keys,
                    step=r["step"],
                    seconds=r["seconds"],
                    grad=r["grad"],
                    TEP=r.get("source0", ""),
                    HAI=r.get("source1", ""),
                    synthetic=r.get("normal", ""),
                    aux_loss=np.mean([a[0] for a in aux]) if aux else "",
                    proxy_minus_clean=np.mean([a[1] for a in aux]) if aux else "",
                )
            )
        if c.new:
            probe = info(c.work / "probe.json")
            config = info(c.work / c.kind / "fixed.json")
            assert probe["name"] == c.name and probe["parent"] == config["parent"]
            checks.append(
                dict(
                    **keys,
                    grad=probe["grad"],
                    reference_grad=probe["reference_grad"],
                    step_norm=probe["step_norm"],
                    reference_step=config["effects"][0]["step"],
                    max_loss_error=max(
                        abs(v - probe["reference"][k])
                        for k, v in probe["first"].items()
                    ),
                    curve_sha=digest(log),
                    probe_sha=digest(c.work / "probe.json"),
                )
            )
        print(c.name, sample, err, flush=True)
    put(TABLES / "inference.csv", identity)
    put(TABLES / "training.csv", curves)
    put(TABLES / "checks.csv", checks)
    for name in ("config.json", "planned.csv"):
        (TABLES / name).write_bytes((ROOT / name).read_bytes())


if __name__ == "__main__":
    main()
