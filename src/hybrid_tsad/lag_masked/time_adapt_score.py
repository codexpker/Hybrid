"""QUERY and monitoring banks. Prediction has no label input."""

import time
import numpy as np
import torch
from .time_adapt import (
    SEEDS,
    DOMAINS,
    ck,
    members,
    old,
    paths,
    INPUT,
    load,
    digest,
    write,
    read,
    prev,
)
from . import correspondence_predict as fast

FIELDS = ["official", "own", "joint", "own2", "joint2", "absolute", "cosine"]


def evidence(m, x, masks):
    s, o, j = [
        torch.stack(v)
        for v in zip(*(fast.forward(m, x, h.expand(len(x), -1, -1)) for h in masks))
    ]
    score = s.mean(0)
    a = x[:, -1] - o.mean(0)
    b = x[:, -1] - j.mean(0)
    direct = (x[None, :, -1] - j).abs().mean((0, 2))
    return torch.stack(
        [
            score,
            a.abs().mean(1),
            b.abs().mean(1),
            a.square().mean(1),
            b.square().mean(1),
            direct,
            score - direct,
        ],
        1,
    )


class Scorer:
    def __init__(self, m, c, n=96):
        self.n = n
        self.m = m
        self.x = torch.zeros((n, 192, c), device="cuda")
        self.masks = fast.evaluation_masks(c, "cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                evidence(m, self.x, self.masks)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.result = evidence(m, self.x, self.masks)

    def __call__(self, x, ends, verify=False):
        win = x.unfold(0, 192, 1).transpose(1, 2)
        i = torch.as_tensor(ends - 191, device="cuda", dtype=torch.long)
        assert i.min() >= 0 and i.max() < len(win)
        pieces = []
        error = 0.0
        for j, ids in enumerate(i.split(self.n)):
            self.x[: len(ids)].copy_(win[ids])
            self.graph.replay()
            pieces.append(self.result[: len(ids)].clone())
            if verify and j == 0:
                err = fast.validate(
                    self.result[:4, :3], fast.predict(self.m, self.x[:4], fast.full)
                )
                error = max(error, err)
        a = torch.cat(pieces).cpu().numpy()
        assert np.isfinite(a).all()
        return a, error


def archived(seed, stage, task, info, model):
    if stage == "U":
        return None, None
    z = stage == "Z" and seed == 2025
    path = (
        prev.it.OUT / "banks/C/Z"
        if z
        else old(seed) / "banks" / ("Z" if stage == "Z" else "GenericS")
    ) / (task + ".npz")
    r = read(path.with_suffix(".json"))
    assert (
        r["input"] == info["numeric"]
        and r["model"] == model
        and digest(path) == r["sha"]
    )
    a, b = info["panels"]["query"]
    assert [a, b] == r["panels"]["query"] and r["start"] <= a < b <= r["stop"]
    with np.load(path) as f:
        if z:
            j = f["residual"].astype(float)
            o = j + (f["prediction"].astype(float) - f["own"])
            vals = np.c_[f["scores"][:, 0], abs(o).mean(1), abs(j).mean(1)]
        else:
            vals = f["values"]
    return vals[a - r["start"] : b - r["start"]], r["sha"]


def dest(domain, seed, stage, t):
    return paths(domain, seed) / "scores" / stage / (t + ".npz")


def ready(d, s, k):
    return k != "U" or (paths(d, s) / "verified.json").exists()


def jobs():
    for k in ("U", "Z", "S"):
        for d in DOMAINS:
            for s in SEEDS:
                for t in members(d):
                    yield d, s, k, t


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    key = None
    todo = list(jobs())
    while True:
        waiting = False
        for d, s, k, t in todo:
            file = dest(d, s, k, t)
            if file.with_suffix(".json").exists():
                continue
            if not ready(d, s, k):
                waiting = True
                continue
            file.parent.mkdir(parents=True, exist_ok=True)
            lock = file.with_suffix(".claim")
            try:
                lock.touch(exist_ok=False)
            except FileExistsError:
                continue
            if file.with_suffix(".json").exists():
                lock.unlink()
                continue
            start = time.monotonic()
            info = read(INPUT / t / "identity.json")
            if key != (d, s, k):
                key = d, s, k
                path = ck(*key)
                sha = digest(path)
                if k == "U":
                    assert sha == read(paths(d, s) / "verified.json")["checkpoint"]
                m, state = load(path)
                assert m.cell == "C" and (k == "Z" or state["step"] == 2000)
                scorer = Scorer(m, info["channels"])
            orig, prior = archived(s, k, t, info, sha)
            a, b = info["panels"]["query"]
            u = np.load(INPUT / t / "plan.npz")["u"]
            # Fixed monitoring grid for adaptation inclusion diagnostics.
            monitor = np.unique(u)[::16]
            assert monitor[-1] < a - 191
            axis = np.r_[np.arange(a, b), monitor]
            assert info["numeric"] == digest(INPUT / t / "numeric.npy")
            x = torch.as_tensor(
                np.load(INPUT / t / "numeric.npy"), device="cuda", dtype=torch.float32
            )
            scores, error = scorer(x, axis - info["origin"], True)
            data = scores[: b - a].astype(float)
            check = 0.0
            if orig is not None:
                np.testing.assert_allclose(data[:, :3], orig, rtol=2e-5, atol=2e-5)
                check = float(np.max(np.abs(data[:, :3] - orig)))
                data[:, :3] = orig
            np.savez(file, values=data, monitor=monitor, monitor_values=scores[b - a :])
            row = dict(
                domain=d,
                task=t,
                seed=s,
                stage=k,
                start=a,
                stop=b,
                n=b - a,
                monitored=len(monitor),
                model=sha,
                input=info["numeric"],
                archive=prior,
                sha=digest(file),
                error=error,
                archive_error=check,
                seconds=time.monotonic() - start,
            )
            write(file.with_suffix(".json"), row)
            print(s, k, t, b - a, round(row["seconds"], 1), check, flush=True)
            lock.unlink()
            break
        else:
            if waiting:
                time.sleep(8)
                continue
            return


if __name__ == "__main__":
    run()
