"""One bank per seed. Truth indices are applied only after computing scores."""

import sys
import time
import torch
import numpy as np
from scipy.special import logsumexp
from ..conditional_response.diagnostics import samples, g
from ..tf_sender.diagnostics import controls
from ..conditional_response.campaign import wait
from ..tf_multiscale.readout import Replay
from .common import CFG, folder, read, digest, write
from .model import Model, STATES
from .scores import Engine, ALL, weak


def oracle(x, order, lag, sig, n):
    i = np.arange(len(x))[:, None]
    y = x.transpose(0, 2, 1).astype(np.float64)
    z = (y[i, order[:, 4:], -n:] - 0.8 * y[i, order[:, :4], -n - lag : -lag]).sum(2) / (
        sig * np.sqrt(n)
    )
    t = 0.35 * np.sqrt(n) * z
    return np.stack(
        [logsumexp(np.logaddexp(t, -t), axis=1) - np.log(8), abs(z[:, 0])], 1
    )


@torch.no_grad()
def run(seed):
    root = folder(seed)
    wait(root / "frozen.json")
    start = time.monotonic()
    net = Model(seed, STATES)
    doc = read(root / "heads.json")
    engine = Engine(net.tf.bias, doc)
    cache = {}

    def basic(z, w):
        sy, lo, _ = engine(z, w, local=True)
        return torch.stack([torch.cat([sy[k][:, None], lo[k]], 1) for k in ALL])

    def forward(x):
        z, _, r, _ = net(x, detail=True)
        return basic(z, weak(r, True))

    def take(s, ids):
        ix = torch.arange(len(ids), device="cuda")
        return torch.stack([s[:, :, 0], s[:, ix, ids + 1]], -1).cpu().numpy()

    def tensor(a):
        return torch.as_tensor(a, device="cuda")

    timing = g.timing
    timing.CLEAN = (*timing.CLEAN[:2], 2026137000)
    timing.BANKS = (*timing.BANKS[:2], ("confirm", 2026135000, 2026136000))
    graph = Replay(forward, torch.randn(128, 8, 192, device="cuda"))
    for k, (lag, sig) in enumerate(g.STRATA):
        for bank in range(3):
            cells, perm, *_ = timing.inputs(bank, lag, sig)
            order = perm.argsort(1)
            ids = tensor(order[:, 4])
            rows = []
            for c in range(4):
                x = tensor(cells[c]).mT.contiguous()
                z, a, r, _ = net(x, detail=True)
                alt, b, u, _ = net(
                    x, detail=True, alternate=tensor(cells[3 - c]).mT.contiguous()
                )
                assert all(
                    torch.equal(getattr(r, f), getattr(u, f))
                    for f in ("levels", "ok", "sender", "lag")
                )
                for name in STATES:
                    for p, q in zip(a[name], b[name]):
                        assert all(
                            torch.equal(j, other) for j, other in zip(p[1:], q[1:])
                        )
                assert torch.equal(z[..., 1:], alt[..., 1:])
                w = weak(r, True)
                rows.append(
                    np.concatenate(
                        [
                            take(basic(z, w), ids),
                            take(basic(alt, w), ids),
                            take(basic(alt, weak(u, True)), ids),
                        ],
                        2,
                    )
                )
            cache[f"t{k}_{bank}"] = np.stack(rows, 1)
        for label in ("historical", "confirm"):
            first, count, *lengths = CFG["weak"][label]
            x, order = g.batch(first + k * 100000, count, k)
            for n in lengths:
                trials = []
                ideal = []
                for sign in (0, 1, -1):
                    data = g.edit(x, order[:, [0, 4]], sign * 0.35 * sig, n)
                    if sign or n == 8:
                        values = np.concatenate(
                            [
                                take(
                                    graph(block.mT.contiguous()),
                                    tensor(order[i * 128 : (i + 1) * 128, 4]),
                                )
                                for i, block in enumerate(tensor(data).split(128))
                            ],
                            1,
                        )
                        if not sign:
                            normal = values
                    else:
                        values = normal
                    trials.append(values)
                    ideal.append(oracle(data, order, lag, sig, n))
                cache[f"{label}{n}_{k}"] = np.stack(trials, 1)
                cache[f"ideal{label}{n}_{k}"] = np.stack(ideal)
        print(seed, k, time.monotonic() - start)

    items = list(controls())
    counter = {"normal": 0, "legal_step": 0}
    for kind, x, m in samples(None, 2):
        if kind in counter:
            items.append((x, m, counter[kind], 0, "step", kind))
            counter[kind] += 1
    values = []
    for i in range(0, len(items), 128):
        part = items[i : i + 128]
        x = tensor(np.stack([t[0] for t in part]))
        scores = graph(x)
        order = []
        for _, m, *_ in part:
            order.append(
                [0, m["r"] + 1, m["d"] + 1]
                + [a + 1 for a in range(8) if a not in (m["r"], m["d"])]
            )
        values.append(
            scores.gather(2, tensor(order)[None].expand(len(ALL), -1, -1)).cpu().numpy()
        )
    cache["ctrl"] = np.concatenate(values, 1)
    cache["labels"] = np.asarray([row[2:] for row in items])
    path = root / "controlled.npz"
    np.savez(path, **cache)
    write(
        root / "controlled.json",
        dict(
            sha=digest(path),
            names=ALL,
            stamp=digest(root / "frozen.json"),
            seconds=time.monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
        ),
    )
    print("done", seed)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(int(sys.argv[1]))
