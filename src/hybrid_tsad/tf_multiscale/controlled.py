"""Frozen controls on the original paired backgrounds. Private outputs only."""

import time
import torch
import numpy as np
from ..conditional_response.diagnostics import samples, g
from ..tf_sender.diagnostics import controls
from ..lag_masked.data import write, digest
from .model import Model, STATES, ROOT, read
from .scores import Scores


@torch.no_grad()
def generate():
    t = time.monotonic()
    net = Model(STATES)
    eng = Scores(net.tf.bias, read(ROOT / "frozen.json")["coeff"])
    cache = {}
    names = []

    def score(z, ids):
        sy, local = eng(z, local=True)
        if not names:
            names.extend(sy)
        i = torch.arange(len(ids), device="cuda")
        result = torch.stack([torch.stack([sy[k], local[k][i, ids]], 1) for k in names])
        return result.cpu().numpy()

    def tensor(x):
        return torch.as_tensor(x, device="cuda")

    timing = g.timing
    timing.CLEAN = (*timing.CLEAN[:2], 2026137000)
    timing.BANKS = (*timing.BANKS[:2], ("confirm", 2026135000, 2026136000))
    for k, (lag, sig) in enumerate(g.STRATA):
        for bank in range(3):
            cells, perm, *_ = timing.inputs(bank, lag, sig)
            order = perm.argsort(1)
            ids = tensor(order[:, 4])
            ix = torch.arange(len(ids), device="cuda")
            rows = []
            changes = []
            for c in range(4):
                x = tensor(cells[c]).mT.contiguous()
                z, a, r, _ = net(x, detail=True)
                j, b, u, _ = net(
                    x, detail=True, alternate=tensor(cells[3 - c]).mT.contiguous()
                )
                assert all(
                    torch.equal(getattr(r, f), getattr(u, f))
                    for f in ("levels", "ok", "sender", "lag")
                )
                assert torch.equal(z[..., 1:], j[..., 1:])
                for key in STATES:
                    for p, q in zip(a[key], b[key]):
                        assert all(torch.equal(o, w) for o, w in zip(p[1:], q[1:]))
                ok = r.ok[ix, ids]
                hit = ok & (r.sender[ix, ids] == tensor(order[:, 0]))
                changed = r.peer[ix, ids] != u.peer[ix, ids]
                changes.append(
                    torch.stack(
                        [
                            ok,
                            hit,
                            hit & (r.lag[ix, ids] == lag),
                            *[ok & changed[:, -n:].any(1) for n in (4, 8, 16, 32)],
                        ]
                    )
                    .cpu()
                    .numpy()
                )
                rows.append(np.concatenate([score(z, ids), score(j, ids)], 2))
            cache[f"t{k}_{bank}"] = np.stack(rows, 1)
            cache[f"edges{k}_{bank}"] = np.stack(changes)
        x, order = g.batch(65000000 + k * 100000, 1024, k)
        weak = []
        for sign in (0, 1, -1):
            data = g.edit(x, order[:, [0, 4]], sign * 0.35 * sig, 8)
            weak.append(
                np.concatenate(
                    [
                        score(
                            net(b.mT.contiguous()),
                            tensor(order[i * 128 : (i + 1) * 128, 4]),
                        )
                        for i, b in enumerate(tensor(data).split(128))
                    ],
                    1,
                )
            )
        cache[f"w{k}"] = np.stack(weak, 1)
        print(k, time.monotonic() - t)
    items = list(controls())
    counter = {"normal": 0, "legal_step": 0}
    for kind, x, m in samples(None, 2):
        if kind in counter:
            items.append((x, m, counter[kind], 0, "step", kind))
            counter[kind] += 1
    values = []
    for i in range(0, len(items), 128):
        part = items[i : i + 128]
        x = tensor(np.stack([a[0] for a in part]))
        sy, lo = eng(net(x), local=True)
        order = []
        for _, m, *_ in part:
            order.append(
                [m["r"], m["d"]] + [a for a in range(8) if a not in (m["r"], m["d"])]
            )
        ids = tensor(order)
        values.append(
            torch.stack(
                [torch.cat([sy[k][:, None], lo[k].gather(1, ids)], 1) for k in names]
            )
            .cpu()
            .numpy()
        )
    cache["ctrl"] = np.concatenate(values, 1)
    cache["labels"] = np.asarray([row[2:] for row in items])
    path = ROOT / "controlled.npz"
    np.savez(path, **cache)
    write(
        ROOT / "controlled.json",
        dict(
            seconds=time.monotonic() - t,
            peak_bytes=torch.cuda.max_memory_allocated(),
            sha=digest(path),
            names=names,
        ),
    )
    print("done")


if __name__ == "__main__":
    torch.set_num_threads(1)
    from ..conditional_response.campaign import wait

    wait(ROOT / "frozen.json")
    generate()
