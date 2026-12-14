"""Shard the costly time-only read. Only the final two patches feed the six readouts."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .fusion_bank import OUT, Target, digest, newmodel, params, setup, tasks, write
from .guided_model import GuidedRead
from .guided_real import calibration, graph_runner, source_blocks, target_blocks
from .guided_score import evaluation_masks, extract_fixed, score, system


class LastTwo(GuidedRead):
    def forward(self, hidden, visible, valid, **kw):
        assert (
            self.arm == "alpha0" and not kw.get("details", False) and not self.training
        )
        hid = hidden[:, :, -2:]
        ids = self.index[-2:]
        available = valid[:, :, ids] & self.inside[None, None, -2:, :, None]
        raw = visible[:, :, ids] * available
        # Use the exact stored basis, including roundoff at order zero.
        mat = torch.einsum(
            "if,bnf,jf->bnij", self.basis, raw.new_ones(len(raw), 2, 16), self.basis
        )
        re = torch.einsum("bcnlt,bnft->bcnlf", raw, mat).unflatten(-1, (4, 4))
        coef = torch.cat((re, torch.zeros_like(re)), -1).permute(0, 2, 4, 1, 3, 5)
        h = hid.permute(0, 2, 1, 3)[:, :, None, :, None, :].expand(-1, -1, 4, -1, 7, -1)
        vis = available.permute(0, 2, 1, 3, 4)[:, :, None].expand(-1, -1, 4, -1, -1, -1)
        lag = (
            (ids[-1, 0, 0] - ids[-1, :, 0])
            .float()
            .div(32)[None, None, None, None, :, None]
            .expand(len(hid), 2, 4, hid.shape[1], -1, -1)
        )
        token = torch.cat((coef, vis.float(), lag, h), -1).flatten(3, 4)
        key = self.key(token) + self.band[None, None, :, None, :]
        val = self.value(token)
        q = (
            self.query(hid).permute(0, 2, 1, 3)[:, :, None]
            + self.band[None, None, :, None, :]
        )
        legal = available.any(-1).permute(0, 2, 1, 3).flatten(-2)
        bias = self.guide_bias(visible, valid)[:, None, None]
        read = F.scaled_dot_product_attention(
            q,
            key,
            val,
            attn_mask=bias.masked_fill(~legal[:, :, None, None, :], -torch.inf),
            dropout_p=0.0,
        )
        weights = self.band_weight(hid).softmax(-1).permute(0, 2, 3, 1)
        read = (read * weights[..., None]).permute(0, 3, 1, 2, 4).flatten(-2)
        return F.pad(self.output(read), (0, 0, 10, 0))


def pieces():
    for name in tasks():
        panels = json.loads(
            (
                Path("results/lag_masked_guided_v1/banks/C/2025/Z") / (name + ".json")
            ).read_text()
        )["panels"]
        a = min(p[0] for p in panels.values())
        b = max(p[1] for p in panels.values())
        for i in range(a, b, 25000):
            yield name, a, b, i, min(b, i + 25000)


def part(name, i):
    return OUT / "parts" / (name + "_" + str(i) + ".npz")


@torch.no_grad()
def execute(worker, total, bench=False):
    setup(2025)
    if bench:
        from .guided_train import load

        m = load(OUT / "time/latest.pt")[0]
        sha = "bench"
    else:
        m, sha = newmodel("Time")
    ref = calibration(m, source_blocks(), params("Time"), sha) if not bench else None
    if not bench:
        (OUT / "parts").mkdir(exist_ok=True)
    m.read.__class__ = LastTwo
    cache = {}
    for j, (name, a, b, i, end) in enumerate(pieces()):
        dst = part(name, i)
        if not bench and (j % total != worker or dst.exists()):
            continue
        if bench and name not in ("PSM", "SWAT", "machine-1-1"):
            continue
        if bench and i != a:
            continue
        t = Target(name)
        bs = 64
        if not bench:
            if name not in cache:
                m.read.__class__ = GuidedRead
                cache[name] = calibration(
                    m, target_blocks(t), params("Time", name), sha
                )
                m.read.__class__ = LastTwo
            pars = [ref, cache[name]]
        else:
            from .fusion_normal import calib

            pars = [{"params": calib("B1")}] * 2
        run = graph_runner(m, t.get(np.arange(i, i + bs)), pars)
        torch.cuda.synchronize()
        start = time.perf_counter()
        results = []
        error = 0
        for step, k in enumerate(range(i, min(i + bs * 32, end) if bench else end, bs)):
            w = t.get(np.arange(k, k + bs).clip(max=end - 1))
            v = run(w)
            if step % 128 == 0 or k + bs >= end:
                m.read.__class__ = GuidedRead
                d = extract_fixed(w, m, evaluation_masks(w.shape[-1], "cuda"))[0]
                m.read.__class__ = LastTwo
                expected = torch.stack(
                    [system(score(d, p["params"])[0]) for p in pars], 1
                )
                error = max(error, (v - expected).abs().max().item())
                torch.testing.assert_close(v, expected, rtol=2e-5, atol=2e-5)
            results.append(v[: end - k])
        arr = torch.cat(results).cpu().numpy()
        elapsed = time.perf_counter() - start
        print(name, i, len(arr), error, len(arr) / elapsed, flush=True)
        if not bench:
            assert len(arr) == end - i and np.isfinite(arr).all()
            np.savez_compressed(dst, v=arr, elapsed=elapsed, network=sha, error=error)
        del run, results


def merge():
    for name in tasks():
        dest = OUT / "Time" / (name + ".npz")
        parts = [(a, b, i, end) for task, a, b, i, end in pieces() if task == name]
        vals = []
        duration = 0
        err = 0
        for a, b, i, end in parts:
            with np.load(part(name, i)) as f:
                assert (
                    str(f["network"]) == digest(OUT / "time/selected.pt")
                    and len(f["v"]) == end - i
                )
                vals.append(f["v"])
                duration += float(f["elapsed"])
                err = max(err, float(f["error"]))
        assert len(np.concatenate(vals)) == b - a
        np.savez_compressed(dest, v=np.concatenate(vals))
        write(
            dest.with_suffix(".json"),
            dict(
                start=a,
                stop=b,
                seconds=duration,
                sha=digest(dest),
                model=digest(OUT / "time/selected.pt"),
                max_error=err,
                task=name,
            ),
        )


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge()
    elif sys.argv[1] == "bench":
        execute(0, 1, True)
    else:
        execute(*map(int, sys.argv[1:]))
