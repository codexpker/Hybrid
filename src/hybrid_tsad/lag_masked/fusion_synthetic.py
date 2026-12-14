"""Use original five-mask local banks, regenerate R and independent cal only."""

import sys

import numpy as np
import pandas as pd
import torch

from .fusion_bank import OUT, reliability, setup
from .fusion_score import calibrated
from .guided_metrics import compare
from .guided_score import context, evaluation_masks, extract_fixed, score
from .guided_synthetic import network, timing
from .guided_train import OUT as OLD
from .interval_relation import STRATA, batch, sample


def gate(x):
    mask = evaluation_masks(8, "cuda").repeat_interleave(16, -1)
    data = torch.as_tensor(x, device="cuda", dtype=torch.float32)
    return (
        torch.cat([reliability(context(w.mT, mask)) for w in data.split(128)])
        .cpu()
        .numpy()
    )


def cal(seed):
    x = np.stack([sample("cal", k)[0] for k in range(6)], 1).reshape(-1, 192, 8)
    r = {"n": len(x) // 2, "R": gate(x)}
    masks = evaluation_masks(8, "cuda")
    for tag, name, j in [
        ("C", "frozen", seed),
        ("B1", "B1", seed),
        ("OLS", "regression", 0),
    ]:
        m, _ = network(name, j)
        pars = torch.load(
            OLD / "mechanism" / f"{name}{j}" / "calibration.pt",
            map_location="cuda",
            weights_only=False,
        )["params"]
        a = []
        for w in torch.as_tensor(x, device="cuda", dtype=torch.float32).split(96):
            v = extract_fixed(w, m, masks)[0]
            s = score(v, pars)[0]
            a.append(torch.stack([s[:, 0].mean(-1), s[:, -1].amax(-1)], 1))
        both = torch.cat(a).cpu().numpy()
        r[tag] = both[:, 0]
        if tag != "C":
            r[tag + "_a2"] = both[:, 1]
    return r


@torch.no_grad()
def run(seed):
    setup(seed)
    if len(timing.BANKS) == 2:
        timing.BANKS = (*timing.BANKS, ("confirm", 2026135000, 2026136000))
        timing.CLEAN = (*timing.CLEAN, 2026137000)
    ref = cal(seed)
    np.savez_compressed(OUT / f"synref{seed}.npz", **ref)
    rows = []
    for k, (lag, sig) in enumerate(STRATA):
        banks = [
            dict(np.load(OLD / "mechanism" / n / f"{k}.npz"))
            for n in (f"frozen{seed}", f"B1{seed}", "regression0")
        ]
        for key in ("test", "confirm", "timing0", "timing1", "timing2"):
            a, b, c = [f[key] for f in banks]
            weak = key in ("test", "confirm")
            if weak:
                x, p = (
                    sample("test", k)
                    if key == "test"
                    else batch(65000000 + k * 100000, 1024, k)
                )
                for f in banks:
                    np.testing.assert_array_equal(f[key + "_order"], p)
                r = np.tile(gate(x), 3)
            else:
                cells, p, *_ = timing.inputs(int(key[-1]), lag, sig)
                for f in banks:
                    np.testing.assert_array_equal(
                        f["receiver" + key[-1]], p.argsort(1)[:, 4]
                    )
                r = gate(cells[:4].reshape(-1, 192, 8))
            data = dict(C=a[:, :, 0].mean(-1).ravel(), R=r)
            for tag, m in (("B1", b), ("OLS", c)):
                data[tag] = m[:, :, 0].mean(-1).ravel()
                data[tag + "_a2"] = m[:, :, -1].max(-1).ravel()
            scores, cuts, g = calibrated(ref, data, ("B1", "OLS"), False)
            for name, v in scores.items():
                d = v.reshape(len(a), -1)
                pair = (
                    [
                        ("both", d[:1], d[1:]),
                        ("positive", d[:1], d[1]),
                        ("negative", d[:1], d[2]),
                    ]
                    if weak
                    else [
                        ("balanced", d[:2], d[2:]),
                        ("early", d[0], d[2]),
                        ("late", d[1], d[3]),
                    ]
                )
                for label, neg, pos in pair:
                    rows.append(
                        dict(
                            seed=seed,
                            lag=lag,
                            sigma=sig,
                            bank=key,
                            method=name,
                            edit=label,
                            n=d.shape[1],
                            R=r.mean(),
                            gate=g["B1"].mean(),
                            **compare(neg.ravel(), pos.ravel(), cuts[name]),
                        )
                    )
        print(seed, k, flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"synthetic{seed}.csv", index=False)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        run(int(arg))
