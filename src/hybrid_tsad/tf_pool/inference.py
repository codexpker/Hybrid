"""Independent four-call back32 inference. Inputs B,C,192 in archived units."""

import time
import sys
import numpy as np
import torch
from .model import Model
from .scores import combine, add, weak
from .common import read, folder, check, digest, base, write


class Endpoint:
    def __init__(self, seed, name="B3", verify=True):
        assert name in ("B0", "B1", "B2", "B2-end", "B3")
        root = folder(seed)
        path = root / "heads.json"
        doc = read(path)
        assert doc["registration"] == check(seed)
        if verify:
            stamp = read(root / "frozen.json")
            assert stamp["heads"] == digest(path)
            for k, h in stamp["weights"].items():
                if k != "AR16":
                    assert digest(base(seed) / k / "final.pt") == h
        self.m = Model(seed, ["back32"])
        self.pool = name.startswith("B2") or name == "B3"
        self.w = torch.tensor(
            doc["weights"]["B2" if self.pool else ("A0" if name == "B0" else name)],
            device="cuda",
        )
        self.g = doc["gamma"].get(name)
        self.end = name == "B2-end"

    @torch.no_grad()
    def __call__(self, x, observed=None):
        z, _, ref, _ = self.m(x, observed, detail=True)
        s = combine(z[0], self.w, self.m.tf.bias, self.pool)[0]
        if self.g is not None:
            from .scores import evidence

            return add(
                s,
                self.g,
                evidence(
                    ref.z,
                    ref.mask & ref.ok[..., None],
                    ref.levels[..., 6],
                    (1,) if self.end else (4, 8, 16, 32),
                ),
            )
        return s


def benchmark(seed):
    from ..tf_multiscale.evaluate import select_data
    from ..tf_multiscale.readout import Replay
    from ..lag_masked.data import Source
    from .scores import Engine, ALL
    from .model import STATES

    start = time.monotonic()
    root = folder(seed)
    full = Model(seed, STATES)
    engine = Engine(full.tf.bias, read(root / "heads.json"))
    panels = []
    for domain, x in select_data(Source()):
        for n in (1, 16):
            b = x[:n].contiguous()
            z, _, ref, _ = full(b, detail=True)
            sy = engine(z, weak(ref))[0]
            assert set(sy) == set(ALL)
            panels.append((domain, b, sy))
    del full
    out = []
    for k in ("B0", "B1", "B2", "B2-end", "B3"):
        e = Endpoint(seed, k)
        count = sum(p.numel() for p in e.m.parameters())
        for domain, b, sy in panels:
            y = e(b)
            torch.testing.assert_close(y, sy[k])
            graph = Replay(e, b)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t = time.monotonic()
            for _ in range(32):
                pred = graph(b)
            torch.cuda.synchronize()
            sec = time.monotonic() - t
            torch.testing.assert_close(pred, y)
            out.append(
                dict(
                    model=k,
                    batch=len(b),
                    domain=domain,
                    parameters=count,
                    scalars=4 + int(e.g is not None),
                    ms_window=1000 * sec / (32 * len(b)),
                    peak_bytes=torch.cuda.max_memory_allocated(),
                    error=float(abs(pred - sy[k]).max()),
                )
            )
            del graph
        del e
    write(root / "benchmark.json", dict(seconds=time.monotonic() - start, rows=out))


if __name__ == "__main__":
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    if len(sys.argv) == 2:
        from ..conditional_response.campaign import wait

        wait(folder(seed) / "frozen.json")
        benchmark(seed)
    else:
        model = Endpoint(seed, sys.argv[2])
        a = np.load(sys.argv[3])
        x = torch.as_tensor(a["x"], device="cuda", dtype=torch.float32)
        v = (
            torch.as_tensor(a["valid"], device="cuda", dtype=torch.bool)
            if "valid" in a
            else x.isfinite()
        )
        np.save(
            sys.argv[4],
            torch.cat([model(b, h) for b, h in zip(x.split(16), v.split(16))])
            .cpu()
            .numpy(),
        )
