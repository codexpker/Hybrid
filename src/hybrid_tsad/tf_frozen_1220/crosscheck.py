"""Optional private reproduction using the reviewed independent NumPy script."""

import importlib.util
from pathlib import Path
import sys
import numpy as np
from .freeze import D, p, banks
from .paired import save


def compare(path):
    assert (
        p.digest(path)
        == "a100f67e4d47aa5e2aec6ccc52863eb606371a5f7704381af23b7e7b19b97472"
    )
    spec = importlib.util.spec_from_file_location("check_weak", path)
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    a = np.load(D / "inputs.npz")
    rows = []
    for i, (lag, sd) in enumerate(lib.STRATA):
        n = 2048
        raw, inv = lib.generate(1610000000, n, i)
        assert p.sha(raw.tobytes()) == lib.HASHES[i]
        fit = lib.estimate(raw.astype("f").astype(float)[:, :160])
        native, receiver = banks.weak("v13", i)
        assert np.array_equal(receiver, inv[:, 4])
        values = []
        for j, sign in enumerate((0, 1, -1)):
            edit = raw.copy()
            edit[np.arange(n), -8:, receiver] += sign * 0.35 * sd
            obs = edit.astype("f").astype(float)
            assert np.array_equal(obs.transpose(0, 2, 1), native[j])
            values.append({**lib.stats(obs, fit), **lib.privileged(obs, inv, lag, sd)})
        for j, name in enumerate(("W", "W1", "oracle_mix", "oracle_local")):
            ref = np.stack([z[name] for z in values])
            metrics = lib.metric(ref)
            d = dict(
                stratum=i,
                model=name,
                inputs_equal=True,
                **dict(zip(["positive", "negative", "auc", "tpr", "fpr"], metrics)),
            )
            if j < 2:
                scores = a[f"a{i}"][:, :, j]
                e = abs(scores - ref)
                d.update(
                    max_abs=e.max(),
                    mean_abs=e.mean(),
                    auc_error=lib.metric(scores)[2] - metrics[2],
                    tpr_error=lib.metric(scores)[3] - metrics[3],
                )
            rows.append(d)
    save("A_numpy", rows)


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
