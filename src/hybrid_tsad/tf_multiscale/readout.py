"""One classifier. Train only the designated scalars on the original R stream."""

import math
import sys
import time
import torch
import torch.nn.functional as F
from ..lag_masked.data import Source, digest, write
from ..tf_balance.sampling import batches
from ..conditional_response.campaign import wait
from .model import Model, CFG, ROOT


def adjusted(z, w, kind):
    local = z[..., 0]
    a = local * w[0] + w[1]
    if kind == "Cal":
        return a
    errors = z[..., 1:]
    if kind == "Res4":
        errors = errors.mean(-2, True)
    elif kind == "Res16":
        errors = errors[..., 2:3, :]
    u = errors.abs().asinh()
    return a + w[2] * u[..., 0] + w[3] * u[..., 1]


def system(a, bias):
    return a.flatten(1).logsumexp(1) - math.log(a.shape[1] * 4) + bias


def loss(local, bias, y, valid):
    total = F.binary_cross_entropy_with_logits(system(local, bias), y.amax(1))
    loc = F.binary_cross_entropy_with_logits(
        local, y[..., None].expand_as(local), reduction="none"
    ).mean(-1)
    for k in (0, 1):
        v = valid & (y == k)
        total = total + 0.5 * ((loc * v).sum() / v.sum().clamp_min(1))
    return total


class Replay:
    def __init__(self, m, x):
        self.x = x.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                ref = m(self.x)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = m(self.x)
        self.graph.replay()
        torch.testing.assert_close(self.out, ref)

    def __call__(self, x):
        self.x.copy_(x)
        self.graph.replay()
        return self.out.clone()


def fit(state, kind, data, bias):
    start = time.monotonic()
    w = torch.tensor(
        [1.0, 0.0] if kind == "Cal" else [1.0, 0.0, 0.0, 0.0],
        device="cuda",
        requires_grad=True,
    )
    opt = torch.optim.Adam([w], lr=0.01)
    trace = []
    for i, (z, y, v) in enumerate(data):
        opt.zero_grad(set_to_none=True)
        local = adjusted(z, w, kind)
        if not i:
            assert torch.equal(local, z[..., 0])
        objective = loss(local, bias, y, v)
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_([w], 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            w[0].clamp_(min=0)
            w[2:].clamp_(min=0)
        if i + 1 in (1, 600, 1200):
            trace.append(
                dict(
                    step=i + 1,
                    loss=objective.item(),
                    norm=norm.item(),
                    parameters=w.tolist(),
                )
            )
    return dict(
        state=state,
        kind=kind,
        trace=trace,
        coefficient=w.tolist(),
        seconds=time.monotonic() - start,
    )


@torch.no_grad()
def cache(states, groups):
    m = Model(states)
    audit = {}
    data = {k: [] for k in states}
    graphs = {}
    for i, b, _, _, _ in batches(groups, audit):
        x = b.x.cuda()
        c = x.shape[1]
        if c not in graphs:
            graphs[c] = Replay(m, x)
        z = graphs[c](x)
        y = b.local_label[..., -1].cuda()
        valid = b.observed[..., -1].cuda()
        for state, t in zip(states, z):
            data[state].append((t, y, valid))
        if (i + 1) % 300 == 0:
            print(states, "cached", i + 1)
    assert audit["hashes"]["R"] == CFG["old"]
    torch.cuda.synchronize()
    return data, m.tf.bias


def run(states):
    for k in states:
        if k not in ("A16", "T0"):
            wait(ROOT / k / "final.json")
    start = time.monotonic()
    data, bias = cache(states, Source().groups["fit"])
    elapsed = time.monotonic() - start
    for k in states:
        folder = ROOT / k
        folder.mkdir(exist_ok=True)
        path = folder / "readout.json"
        assert not path.exists()
        kinds = ["Cal", "ResMS"] + {"T0": ["Res4"], "AR16": ["Res16"]}.get(k, [])
        entries = {q: fit(k, q, data[k], bias) for q in kinds}
        write(
            path,
            dict(
                stream=CFG["old"],
                core=digest(ROOT / "plan.json"),
                fit=entries,
                shared=states,
                cache_seconds=elapsed,
                peak_bytes=torch.cuda.max_memory_allocated(),
            ),
        )
        print(k, {q: row["coefficient"] for q, row in entries.items()})


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(sys.argv[1:])
