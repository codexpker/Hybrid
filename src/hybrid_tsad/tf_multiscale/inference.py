"""Independent single-state endpoint. No label, diagnostics, or reference score inputs."""

import math
import sys
import time
import torch
from .model import Model, ROOT, read
from .scores import PAPER, TF, COMPACT, MAIN, DIRECT
from .readout import Replay
from ..lag_masked.data import Source, digest, write


class Endpoint:
    def __init__(self, name=MAIN):
        assert name in PAPER
        state, self.kind = name.split(".")
        config = read(ROOT / "frozen.json")
        self.m = Model([state])
        for k in list(self.m.readers) + (["A-MS"] if state.endswith("MS") else []):
            assert config["sha"][k] == digest(ROOT / k / "final.pt")
        self.w = config["coeff"].get(name)

    @torch.no_grad()
    def __call__(self, raw):
        assert raw.ndim == 3 and raw.shape[-1] == 192 and raw.dtype == torch.float32
        if self.kind == "raw":
            return self.m.tf(raw, raw.isfinite())["system"]
        z = self.m(raw)[0]
        a, c, b, d = self.w
        u, v = z[..., 1], z[..., 2]
        if self.kind == "Res4":
            u, v = u.mean(-1, True), v.mean(-1, True)
        if self.kind == "Res16":
            u, v = u[..., 2:3], v[..., 2:3]
        q = a * z[..., 0] + c + b * torch.asinh(abs(u)) + d * torch.asinh(abs(v))
        return torch.logsumexp(q, (1, 2)) - math.log(q.shape[1] * 4) + self.m.tf.bias


def test(extra=False):
    from .evaluate import select_data
    from .public import Inference
    from .model import STATES

    start = time.monotonic()
    full = Inference(Model(STATES))
    tests = []
    for d, x in select_data(Source()):
        for n in (1, 16):
            a = x[:n].contiguous()
            with torch.no_grad():
                ref = full(a)
            tests.append((d, a, {k: y for k, y in zip(full.names, ref.T)}))
    del full
    records = []
    for k in (
        ["R16.ResMS", "AR16.Res16"]
        if extra
        else [TF, COMPACT, DIRECT, "A-MS.ResMS", MAIN]
    ):
        e = Endpoint(k)
        for d, x, ref in tests:
            y = e(x)
            torch.testing.assert_close(y, ref[k], rtol=2e-5, atol=2e-5)
            p = Replay(e, x)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t = time.monotonic()
            for _ in range(64):
                out = p(x)
            torch.cuda.synchronize()
            wall = time.monotonic() - t
            torch.testing.assert_close(out, y)
            records.append(
                dict(
                    model=k,
                    domain=d,
                    channels=x.size(1),
                    batch=len(x),
                    error=float(abs(y - ref[k]).max()),
                    ms_per_window=1000 * wall / (64 * len(x)),
                    peak_bytes=torch.cuda.max_memory_allocated(),
                )
            )
            del p
        del e
    write(
        ROOT / ("extra_cost.json" if extra else "independent.json"),
        dict(seconds=time.monotonic() - start, records=records),
    )
    print("passed")


if __name__ == "__main__":
    torch.set_num_threads(1)
    if len(sys.argv) == 1 or sys.argv[1:] == ["cost"]:
        from ..conditional_response.campaign import wait

        wait(ROOT / "verified.json")
        test(extra=len(sys.argv) == 2)
    else:
        import numpy as np

        src, dest = sys.argv[1:]
        x = torch.as_tensor(np.load(src), device="cuda", dtype=torch.float32)
        endpoint = Endpoint()
        np.save(dest, torch.cat([endpoint(b) for b in x.split(16)]).cpu().numpy())
