"""Score missing regression/clock controls only. No target evaluation labels."""

import json
import sys
import time

import numpy as np
import torch

from .data import Target, digest, tasks, write
from .fusion_features import reliability as reliability
from .fusion_train import OUT
from .guided_real import calibration, graph_runner, source_blocks, target_blocks
from .guided_score import evaluation_masks, extract_fixed, score
from .guided_train import load
from .interval_relation import setup


def newmodel(tag):
    if tag == "OLS":
        return "regression", "regression"
    path = OUT / "time/selected.pt"
    assert (
        tag == "Time"
        and digest(path)
        == json.loads(path.with_name("done.json").read_text())["selected_sha"]
    )
    return load(path)[0], digest(path)


def params(tag, task=None):
    return OUT / tag / ("shared" if task is None else task) / "cal.pt"


def capture(x, m, pars):
    if m != "regression":
        return graph_runner(m, x, pars)
    masks = evaluation_masks(x.shape[-1], x.device)

    def call():
        data, _ = extract_fixed(x, m, masks)
        return torch.stack(
            [reliability(data[1]), data[2].mean(-1)]
            + [score(data, p["params"])[0][:, -1].amax(-1) for p in pars],
            1,
        )

    def run(new):
        x.copy_(new)
        return call()

    return run


@torch.no_grad()
def main(tag, worker, count):
    setup(2025)
    m, sha = newmodel(tag)
    src = calibration(m, source_blocks(), params(tag), sha)
    for task in tasks()[worker::count]:
        dst = OUT / tag / (task + ".npz")
        if dst.with_suffix(".json").exists():
            continue
        t = Target(task)
        pars = [src, calibration(m, target_blocks(t), params(tag, task), sha)]
        low = min(p[0] for p in t.panels.values())
        high = max(p[1] for p in t.panels.values())
        bs = 64
        run = capture(t.get(np.arange(low, low + bs)), m, pars)
        torch.cuda.synchronize()
        start = time.monotonic()
        v = []
        for i, a in enumerate(range(low, high, bs)):
            x = t.get(np.arange(a, a + bs).clip(max=high - 1))
            val = run(x)
            if i % 192 == 1 or a + bs >= high:
                data, _ = extract_fixed(x, m, evaluation_masks(x.shape[-1], "cuda"))
                baseline = torch.stack(
                    [reliability(data[1]), data[2].mean(-1)]
                    + [score(data, p["params"])[0][:, -1].amax(-1) for p in pars],
                    1,
                )
                torch.testing.assert_close(
                    val if tag == "OLS" else val[:, :, -1],
                    baseline if tag == "OLS" else baseline[:, 2:],
                    rtol=2e-5,
                    atol=2e-5,
                )
            v.append(val[: high - a])
            if i == 60:
                torch.cuda.synchronize()
                print(tag, task, 61 * bs / (time.monotonic() - start), flush=True)
        values = torch.cat(v).cpu().numpy()
        assert len(values) == high - low and np.isfinite(values).all()
        elapsed = time.monotonic() - start
        np.savez_compressed(dst, v=values)
        write(
            dst.with_suffix(".json"),
            dict(
                start=low,
                stop=high,
                seconds=elapsed,
                model=sha,
                sha=digest(dst),
                task=task,
            ),
        )
        print(tag, task, elapsed, flush=True)
        del run, v


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:]))
