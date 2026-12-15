"""Replay inference, audit S/U exposure, measure how much the readout can still change."""

import time
import importlib.metadata
import numpy as np
import torch
import pandas as pd
from .relation_evidence_train import (
    OUT,
    SEEDS,
    checked,
    branch,
    load_head,
    infer,
    digest,
    feature,
    predict,
)
from .data import Source, Target, write
from .generic_structure import location
from .time_adapt import Pool
from .fusion_evaluate import read
from sklearn.metrics import roc_auc_score
from .model import evaluation_masks


def audit():
    rows = []
    torch.set_num_threads(1)
    source = Source()
    for seed in SEEDS:
        cfg = {k: read(OUT / f"{seed}_{k}.json") for k in ("Z", "S", "PSM", "SMD")}
        ref = cfg["S"]
        m, _ = load_head(OUT / f"{seed}_S.json", location("real", "Time", seed, "G"))
        m = m.cuda()
        assert all(
            a["model"] == ref["model"]
            and a["k"] == ref["k"]
            and a["scale"] == ref["scale"]
            and a["source_plan"] == source.schedule(seed, "adapt", 2000, 8)[1]
            for a in cfg.values()
        )
        for i, d in enumerate(["TEP", "HAI", "PSM", "SMD"]):
            if i < 2:
                ids, ends = zip(*source.panel("select", i))
                x = torch.tensor(source.windows(i, ids, ends, "select"), device="cuda")
                f = (
                    torch.cat([feature(b, pair=True) for b in x.split(32)])
                    .cpu()
                    .numpy()
                )
                with torch.no_grad():
                    mses = []
                    for b in x.split(32):
                        for h in evaluation_masks(x.size(-1), "cuda"):
                            r = m(
                                b, h.expand(len(b), -1, -1), loss=False, diagnose=True
                            )
                            mses.append(
                                torch.stack(
                                    [
                                        (r[k].flatten(-2) - b.mT).square().mean((1, 2))
                                        for k in ("own", "reconstruction")
                                    ],
                                    1,
                                )
                            )
                    own, mse = torch.cat(mses).mean(0).tolist()
            else:
                own = mse = None
                assert cfg[d]["target_plan"] == Pool(d).identity
                f = checked(OUT / f"{d}_adapt.npy")
            for key in ["Z", "S"] if i < 2 else ["Z", "S", d]:
                h = cfg[key]
                r = branch(f, h)
                gap = r[:, 1] - r[:, 0]
                rows.append(
                    dict(
                        domain=d,
                        seed=seed,
                        stage=key,
                        own=own,
                        joint=mse,
                        proxy_auc=roc_auc_score(np.tile([0, 1], len(f)), r.flatten()),
                        paired_win=(gap > 0).mean(),
                        mean_gap=gap.mean(),
                        variation_share=h["weights"][3],
                        weight_L1_to_S=np.linalg.norm(
                            np.subtract(h["weights"], ref["weights"]), ord=1
                        ),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "response.csv", index=False)
    timed = []
    for task in ("PSM", "SWAT", "machine-1-1"):
        t = Target(task)
        a, b = t.panels["public"]
        x = t.get(np.arange(a, a + 64))
        f = checked(OUT / f"test_{task}_{a}.npy")[:64]
        np.testing.assert_allclose(feature(x).cpu().numpy(), f, atol=1.0e-6)
        with torch.no_grad():
            v = infer(m, ref, x).cpu().numpy()
            truth = np.load(OUT / f"score_public_{task}_{seed}.npz")
            err = abs(v[:, 2] - truth["E-S"][:64]).max()
            np.testing.assert_allclose(
                v[:, 2], truth["E-S"][:64], atol=0.00003, rtol=0.00003
            )
            np.testing.assert_allclose(
                m.score(x).cpu().numpy(), v[:, 0], atol=0.00003, rtol=0.00003
            )
            for name, fn in [
                ("base", lambda: predict(m, x)),
                ("extra", lambda: feature(x)),
                ("combined", lambda: infer(m, ref, x)),
            ]:
                for _ in range(3):
                    fn()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                before = time.perf_counter()
                for _ in range(20):
                    fn()
                torch.cuda.synchronize()
                timed.append(
                    dict(
                        task=task,
                        seed=seed,
                        channels=x.size(-1),
                        model=name,
                        batch=64,
                        ms_per_window=1000 * (time.perf_counter() - before) / 1280,
                        peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
                        score_max_error=err,
                    )
                )
    pd.DataFrame(timed).to_csv(OUT / "runtime.csv", index=False)
    meta = []
    for p in sorted(OUT.glob("*.json")):
        h = read(p)
        if "sha" in h:
            assert (
                digest(p.with_suffix(".npz" if p.name.startswith("score_") else ".npy"))
                == h["sha"]
            )
            meta.append(dict(file=p.stem, **h))
    write(
        OUT / "index.json",
        dict(
            banks=meta,
            device=torch.cuda.get_device_name(),
            torch=torch.__version__,
            frft=importlib.metadata.version("torch-frft"),
        ),
    )
    print("verified", len(meta))


if __name__ == "__main__":
    audit()
