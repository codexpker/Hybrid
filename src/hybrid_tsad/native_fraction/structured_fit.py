"""Matched normal training, source selection and sealed public-independent mechanism comparison."""

import time
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from .structure_chain import OUT
from .structured_innovation import ARMS, PARS, pack, evaluate
from .joint_trajectory import SEEDS
from .joint_fit import cycles
from .train import normal_groups, batches, digest, write
from .protected_eval import parent
from .peer_state_run import source_flat
from .anchored_probe import records
from .operating_probe import regime


def fitted(arm, seed, init="source"):
    if init == "random":
        return torch.zeros(PARS, device="cuda")
    return torch.load(
        OUT / "models" / f"{arm}_{seed}" / "selected.pt",
        weights_only=True,
        map_location="cuda",
    )


def train(arm, seed):
    dst = OUT / "models" / f"{arm}_{seed}"
    dst.mkdir(parents=True, exist_ok=True)
    if (dst / "receipt.json").exists():
        return
    tic = time.monotonic()
    net, sha = parent("protected", seed, "source")
    fl = source_flat("peer", seed, "source")
    groups = normal_groups("source")

    def build(x):
        return pack(net, fl, x, no_edge=arm == "parent_edges")

    fit = []
    for j, recs in enumerate(groups["fit"]):
        stream, seen, n = cycles(recs, np.random.default_rng(seed + 1009 * j))
        chunks = []
        for _ in range((max(n, 3072) + 31) // 32):
            examples = [next(stream) for i in range(32)]
            x = torch.tensor(
                np.stack([recs[k][s : s + 72] for k, s in examples]),
                dtype=torch.float32,
                device="cuda",
            )
            chunks.append(build(x))
        assert len(seen) == n
        fit.append(torch.cat(chunks))
    val = [
        build(x) for x in batches(groups["select"], np.random.default_rng(88201), 64)
    ]
    w = torch.zeros(PARS, device="cuda", requires_grad=True)
    opt = torch.optim.AdamW([w], lr=0.002)
    rng = np.random.default_rng(seed + 33)
    best = np.inf
    curve = []
    for step in range(961):
        if step % 80 == 0:
            with torch.no_grad():
                sel = [evaluate(f, w, arm, "nll").mean().item() for f in val]
                curve.append(
                    dict(
                        step=step,
                        select=sel,
                        fit=[
                            evaluate(f[:128], w, arm, "nll").mean().item() for f in fit
                        ],
                    )
                )
                if np.mean(sel) < best:
                    selected = step
                    best = np.mean(sel)
                    torch.save(w.detach(), dst / "selected.pt")
        if step == 960:
            break
        opt.zero_grad()
        loss = sum(
            evaluate(f[rng.integers(len(f), size=16)], w, arm, "nll").mean() / 2
            for f in fit
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_([w], 3, error_if_nonfinite=True)
        opt.step()
    write(
        dst / "receipt.json",
        dict(
            seed=seed,
            arm=arm,
            parent=sha,
            curve=curve,
            selected=selected,
            sha=digest(dst / "selected.pt"),
            seconds=time.monotonic() - tic,
        ),
    )


@torch.no_grad()
def core(arm, seed, *, fresh=False):
    dst = OUT / "models" / f"{arm}_{seed}"
    net, _ = parent("protected", seed, "source")
    fl = source_flat("peer", seed, "source")
    w = fitted(arm, seed)
    rows = []
    panels = (
        (("fresh_1204064", 1204064, 1240192),)
        if fresh
        else (("archived", 680001, 721031), ("resampled", 848021, 948031))
    )
    for bank, start, ps in panels:
        plat, receiver = regime(ps, 96)
        for lag, noise, end, platform in [
            (lag, n, 191, False) for lag in (4, 8, 16) for n in (0.04, 0.4)
        ] + [(8, 0.1, t, True) for t in (120, 191)]:
            vals = {}
            for v in (
                ("clean", "propagated", "violation")
                if platform
                else ("clean", "propagated", "delay", "weak")
            ):
                if platform:
                    x, rc = plat[v][:, end - 71 : end + 1], receiver
                else:
                    x, ids = records(start, 96, lag, noise, v)
                    rc = ids[:, 4]
                f, raw = pack(net, fl, x, details=True, no_edge=arm == "parent_edges")
                ix = torch.arange(len(x), device=x.device)
                for state, a in (("trained", w), ("initial", w * 0)):
                    n, local_score, s, _, _, _ = evaluate(f, a, arm, "details")
                    for name, read in (
                        ("system", s),
                        ("local", local_score[ix, rc]),
                        ("joint_nll", n),
                    ):
                        vals[state, name, v] = read.cpu().numpy()
            for pos, neg in (
                (("violation", "propagated"), ("propagated", "clean"))
                if platform
                else (("weak", "clean"), ("delay", "propagated"))
            ):
                for (state, read, view), p in vals.items():
                    if view != pos:
                        continue
                    n = vals[state, read, neg]
                    rows.append(
                        dict(
                            seed=seed,
                            arm=arm,
                            state=state,
                            bank=bank,
                            lag=lag,
                            noise=noise,
                            end=end,
                            stat=read,
                            contrast=pos + "-" + neg,
                            auc=roc_auc_score(
                                np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p, n]
                            ),
                            paired=(p - n).mean(),
                            positive=p.mean(),
                            control=n.mean(),
                        )
                    )
    pd.DataFrame(rows).to_csv(dst / ("fresh.csv" if fresh else "core.csv"), index=False)


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-imports"]:
        print("structured_fit imports OK, output root =", OUT)
        raise SystemExit(0)
    j = int(sys.argv[1])
    arm = ARMS[j]
    for seed in SEEDS:
        if len(sys.argv) > 2 and sys.argv[2] == "fresh":
            core(arm, seed, fresh=True)
        else:
            train(arm, seed)
            core(arm, seed)
        print(arm, seed, flush=True)
