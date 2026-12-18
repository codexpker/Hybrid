"""Frozen endpoint scoring. No label-dependent branches until metrics()."""

import sys
import time
import json
import torch
import numpy as np
import pandas as pd
from .train import ROOT, digest, Detector
from ..lag_masked.innovation_real import entries
from ..lag_masked import guided_synthetic as g
from ..lag_masked.time_visibility.ledger import named, summarize
from ..lag_masked.weak_readout import GRID


def load(folder, stage):
    path = folder / (stage + ".pt")
    assert digest(path) == json.loads(path.with_suffix(".json").read_text())["sha"]
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = Detector(arm=ck["arm"])
    m.load_state_dict(ck["state"])
    return m.cuda().eval()


class Score:
    def __init__(self, m, c):
        self.batch = 2048 // c
        self.x = torch.empty(self.batch, c, 192, device="cuda").normal_()

        def forward():
            o = m(self.x, self.x.isfinite())
            return torch.cat(
                [o["system"][:, None], o["local"].logsumexp(-1) - np.log(4)], -1
            )

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                ref = forward()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = forward()
        self.graph.replay()
        torch.testing.assert_close(self.out, ref)

    def __call__(self, x):
        self.x[: len(x)].copy_(x.mT)
        self.graph.replay()
        return self.out[: len(x)].clone()


@torch.no_grad()
def bench(folder):
    m = load(folder, "Z")
    for c in [8, 25, 38, 51]:
        score = Score(m, c)
        torch.cuda.synchronize()
        start = time.monotonic()
        for i in range(15):
            score.graph.replay()
        torch.cuda.synchronize()
        print(
            c,
            score.batch * 15 / (time.monotonic() - start),
            torch.cuda.max_memory_allocated(),
        )


@torch.no_grad()
def controlled(folder, stage, probe=False):
    from ..lag_masked import propagation_timing as timing

    timing.CLEAN = (*timing.CLEAN[:2], 2026137000)
    timing.BANKS = (*timing.BANKS[:2], ("confirm", 2026135000, 2026136000))
    score = Score(load(folder, stage), 8)
    rows = []

    def run(x, ids):
        z = (
            torch.cat(
                [
                    score(t)
                    for t in torch.as_tensor(
                        x, dtype=torch.float32, device="cuda"
                    ).split(score.batch)
                ]
            )
            .cpu()
            .numpy()
        )
        return z[np.arange(len(x)), ids[:, 4] + 1], z[:, 0]

    def record(kind, bank, values, amp=0, span=0):
        for level, a in zip(["local", "system"], zip(*values)):
            for direction, pair in named(np.stack(a), kind).items():
                rows.append(
                    dict(
                        stage=stage,
                        lag=lag,
                        sigma=sig,
                        bank=bank,
                        kind=kind,
                        level=level,
                        direction=direction,
                        amp=amp,
                        span=span,
                        **summarize(pair, kind == "timing"),
                    )
                )

    for k, (lag, sig) in enumerate(g.STRATA):
        for j in range(3):
            cells, perm, *_ = timing.inputs(j, lag, sig)
            record("timing", j, [run(x, perm.argsort(1)) for x in cells[:4]])
        x, ids = g.batch(65000000 + k * 100000, 1024, k)
        clean = run(x, ids)
        for amp, span in GRID if stage == "Z" and not probe else [(0.35, 8)]:
            record(
                "weak",
                0,
                [clean]
                + [
                    run(g.edit(x, ids[:, [0, 4]], sign * amp * sig, span), ids)
                    for sign in (1, -1)
                ],
                amp,
                span,
            )
        print(stage, "mechanisms", k)
        if probe:
            break
    pd.DataFrame(rows).to_csv(folder / (stage + "_controlled.csv"), index=False)


@torch.no_grad()
def public(folder, stage, probe=False, split="all"):
    m = load(folder, stage)
    prev = None
    for task, get, panels, identity in entries("Z"):
        domain = (
            "SMD"
            if task.startswith("machine-")
            else "SKAB"
            if task.startswith("sk_")
            else task
        )
        if stage != "Z" and (
            domain not in ("PSM", "SMD") or stage not in ("S", domain)
        ):
            continue
        if (split == "swat" and task != "SWAT") or (split == "rest" and task == "SWAT"):
            continue
        path = folder / stage / (task + ".npy")
        path.parent.mkdir(exist_ok=True)
        if path.exists():
            continue
        a, b = panels["public" if stage == "Z" else "query"]
        if stage == "Z" and domain in ("PSM", "SMD"):
            assert panels["query"][0] >= a
            b = max(b, panels["query"][1])
        if probe:
            b = a + 300
        c = get(np.array([a])).shape[-1]
        if c != prev:
            score = Score(m, c)
            prev = c
        start = time.monotonic()
        pieces = []
        for i in range(a, b, score.batch):
            pieces.append(score(get(np.arange(i, min(i + score.batch, b))))[:, 0])
        z = torch.cat(pieces).cpu().numpy()
        assert np.isfinite(z).all() and len(z) == b - a
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, z)
        tmp.replace(path)
        print(stage, task, a, b, round(time.monotonic() - start, 2))
        if probe:
            break


def metrics(folder, *, seed=None):
    from ..lag_masked.fusion_evaluate import RAW, events, labels, subset_metrics
    from sklearn.metrics import roc_curve
    from scipy.stats import rankdata

    rows = []
    spans = []
    for task, _, panels, identity in entries("Z"):
        domain = (
            "SMD"
            if task.startswith("machine-")
            else "SKAB"
            if task.startswith("sk_")
            else task
        )
        sk = domain == "SKAB"
        y = (
            pd.read_csv(RAW / identity, sep=";").anomaly.to_numpy()
            if sk
            else labels(task)
        ) > 0
        z = np.load(folder / "Z" / (task + ".npy"))
        for panel in (
            ["public", "query"]
            if domain in ["PSM", "SMD"] and folder.parent.name == "full"
            else ["public"]
        ):
            a, b = panels[panel]
            pos = y[a:b]
            if np.unique(pos).size < 2:
                assert sk
                continue
            idx = a - panels["public"][0]
            scores = {"Z": z[idx : idx + b - a]}
            assert len(scores["Z"]) == b - a
            if panel == "query":
                for k, stage in [("S", "S"), ("U", domain)]:
                    scores[k] = np.load(folder / stage / (task + ".npy"))
            for stage, s in scores.items():
                base = dict(
                    domain=domain,
                    file=identity if sk else task,
                    task=task,
                    panel=panel,
                    stage=stage,
                    seed=int(folder.name) if seed is None else seed,
                )
                fp, tp, _ = roc_curve(pos, s)
                r = subset_metrics(np.arange(len(s)), s, pos.astype(int), 0, b - a)
                rows.append(
                    dict(
                        **base,
                        **r,
                        tpr5=np.interp(0.05, fp, tp),
                        US_logit_MAE=np.abs(s - scores["S"]).mean()
                        if stage == "U"
                        else 0.0,
                    )
                )
                ranks = rankdata(s) / len(s)
                for i, j in events(pos):
                    spans.append(
                        dict(
                            **base,
                            start=a + i,
                            end=a + j,
                            length=j - i,
                            rank=ranks[i:j].mean(),
                            tail_rank=ranks[max(i, j - 32) : j].mean(),
                        )
                    )
    pd.DataFrame(spans).to_csv(folder / "events.csv", index=False)
    pd.DataFrame(rows).to_csv(folder / "metrics.csv", index=False)


if __name__ == "__main__":
    torch.set_num_threads(1)
    folder = ROOT / sys.argv[2] / sys.argv[1]
    if sys.argv[2] == "probe":
        bench(folder)
        controlled(folder, "Z", True)
        public(folder, "Z", True)
    elif sys.argv[3] == "metrics":
        metrics(folder)
    else:
        stage = sys.argv[3]
        split = sys.argv[4] if len(sys.argv) > 4 else "all"
        if split != "swat" and not (folder / (stage + "_controlled.csv")).exists():
            controlled(folder, stage)
        public(folder, stage, split=split)
