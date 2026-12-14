"""End-to-end parity, strict rank preservation and inference costs on normal inputs."""

import sys
import time

import numpy as np
import pandas as pd
import torch

from .data import gather
from .fusion_bank import reliability
from .fusion_normal import BASE, OLD, OUT, Target, calib, net, setup
from .fusion_predict import predict
from .fusion_score import calibrated, norm
from .guided_score import extract, score


def inputs(tag, task="PSM", target=False):
    weights = OLD / "real" / tag / "source/selected.pt"
    path = OLD / "banks" / tag / "2025/Z"
    if tag == "OLS":
        path = OUT / tag
    return (
        BASE / "models/C/source/selected.pt",
        weights,
        (path / task / "normal.pt" if target else path / "shared/source.pt")
        if tag != "OLS"
        else path / (task if target else "shared") / "cal.pt",
    )


@torch.no_grad()
def check():
    setup(2025)
    witness = []
    for task in ("PSM", "SWAT", "machine-1-1"):
        for role in ("source", task):
            ref = dict(np.load(OUT / "ref" / (role + ".npz")))
            n = int(ref["n"])
            from .fusion_normal import split

            x, e, _ = split(role)
            for tag in ("B1", "OLS", "B2"):
                w = gather(x, e[n : n + 8], "cpu").numpy()
                dat = {
                    k: v[n : n + 8]
                    for k, v in ref.items()
                    if k in ("C", "R", tag, tag + "_a2")
                }
                a, cuts, g = calibrated(ref, dat, (tag,), False)
                p = predict(w, *inputs(tag, task, role != "source"), ref, tag, "cuda")
                for key, b in a.items():
                    np.testing.assert_allclose(b, p[key], rtol=2e-5, atol=2e-5)
                assert np.array_equal(np.array(list(cuts.values())), p["thresholds"])
                witness.append(
                    dict(
                        task=task,
                        permission=role,
                        tag=tag,
                        error=max(float(abs(b - p[k]).max()) for k, b in a.items()),
                    )
                )
        old = BASE / "banks/C" / task / "Z/scores.npz"
        a = np.load(old)["Z_public"]
        z = norm(np.unique(a.astype(float)), ref["C"][:n].astype(float))[0]
        assert (np.diff(z) > 0).all()
    pd.DataFrame(witness).to_csv(OUT / "verify.csv", index=False)


@torch.no_grad()
def benchmark():
    setup(2025)
    ref = dict(np.load(OUT / "ref/source.npz"))
    rows = []
    for task in ("PSM", "SWAT", "machine-1-1"):
        x = Target(task).normal()[0]
        w = gather(x, np.linspace(191, len(x) - 1, 32, dtype=int))
        c, _ = net("C")
        for tag in ("C", "B1", "OLS", "C26"):
            branch, _ = net(tag)
            params = calib(tag) if tag in ("B1", "OLS") else None

            def run():
                a = c.score(w)
                if tag == "C":
                    return a.cpu().numpy()
                if tag == "C26":
                    b = branch.score(w)
                    return norm(a.cpu().numpy(), ref["C"][:252])[0] + 0.5 * norm(
                        b.cpu().numpy(), ref["C26"][:252]
                    )[0].clip(0)
                d, _ = extract(w, branch)
                v = score(d, params)[0][:, -1].amax(-1)
                arr = torch.stack([a, reliability(d[1]), v], 1).cpu().numpy()
                from .fusion_score import combine

                return combine(
                    ref,
                    dict(C=arr[:, 0], R=arr[:, 1], **{tag + "_a2": arr[:, 2]}),
                    (tag,),
                    False,
                )[0][tag + "_H3_tail"]

            for _ in range(3):
                run()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            init = torch.cuda.memory_allocated()
            times = []
            for _ in range(15):
                start = time.perf_counter()
                run()
                times.append(time.perf_counter() - start)
            rows.append(
                dict(
                    task=task,
                    method=tag,
                    channels=w.shape[2],
                    gpu=torch.cuda.get_device_name(),
                    batch=32,
                    median_ms=1000 * np.median(times),
                    windows_s=32 / np.mean(times),
                    extra_mib=(torch.cuda.max_memory_allocated() - init) / 2**20,
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "speed.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1] == "bench":
        benchmark()
    else:
        check()
