"""Recover precisely the timing panels from the initial padded, pre-seal run."""

import os, sys, time, shutil
import numpy as np
from .score import Panel, ARMS, finish_timing, history
from .plan import ROOT, digest, read, write


def repair(k):
    t = time.time()
    assert not (ROOT / "sealed.json").exists()
    d = ROOT / "scores" / str(k) / "controlled"
    b = ROOT / "recovered" / str(k)
    b.mkdir(parents=True, exist_ok=True)
    prior = read(d / "done.json")
    assert "repair" not in prior and prior["sha"] == digest(d / "bank.npz")
    assert prior["trained"] == digest(ROOT / "trained.json")
    shutil.copyfile(d / "done.json", b / "initial.json")
    shutil.copyfile(d / "bank.npz", b / "initial.npz")
    with np.load(d / "bank.npz") as z:
        cache = dict(z)
    panel = Panel(k, ("Z", *ARMS), True)
    out = finish_timing(k, b, panel, prior["names"], cache)
    assert out["alternate"] == prior["alternate"]
    err = 0.0
    with np.load(history(k) / "controlled.npz") as z:
        p = read(history(k) / "controlled.json")["names"].index("B3")
        for i in range(6):
            for j in range(3):
                err = max(
                    err,
                    float(
                        abs(
                            z[f"t{i}_{j}"][p, :, :, 0]
                            - cache[f"t_old_{i}_{j}"][..., out["names"].index("Z0.Z")]
                        ).max()
                    ),
                )
    print(k, err)
    assert err < 0.002
    os.replace(b / "bank.npz", d / "bank.npz")
    write(
        d / "done.json",
        dict(
            prior,
            sha=out["sha"],
            repair=dict(
                before=prior["sha"],
                device=os.environ["CUDA_VISIBLE_DEVICES"],
                start=t,
                seconds=time.time() - t,
                max_error=err,
            ),
        ),
    )


if __name__ == "__main__":
    repair(int(sys.argv[1]))
