"""Four consumers of immutable, disjoint chunks. Never load QUERY labels."""

import time
import sys
from functools import lru_cache
import numpy as np
import torch
from ..tf_pool.fit import cache as common_fit
from ..tf_pool.common import folder as old, write
from ..tf_multiscale.evaluate import select_data
from ..tf_multiscale.readout import Replay
from ..lag_masked.data import Source
from .inference import Endpoint, components, feature, state
from .common import ROOT, YEARS, locked, read, folder, digest
from .schedule import arrays, window


def pieces(y, plan):
    yield "source", None, None
    for name, d, j in [
        ("HAI", "extra", 1),
        ("TEP", "extra", 0),
        ("SMD", "SMD", None),
        ("PSM", "PSM", None),
    ]:
        mask = plan["valid"].copy()
        if j is not None:
            mask &= plan[d + "domain"] == j
        ids = np.flatnonzero(mask)
        for i in range(0, len(ids), 4000):
            yield name + str(i), d, ids[i : i + 4000]


@torch.no_grad()
def source(y, net):
    data, refs, pairs, bias, meta = common_fit(y)
    assert torch.equal(bias, net.m.tf.bias) and meta["hits"] == 700
    raw = torch.cat([feature(z["back32"], w[:, 0], net) for z, _, _, w in data])
    label = torch.cat([labels.amax(1) for _, labels, _, _ in data])
    z, w = zip(*[refs[i] for i, _, _ in pairs])
    clean = raw.new_empty(len(z), raw.shape[1])
    for channels in {v.shape[0] for v in z}:
        ix = [i for i, v in enumerate(z) if v.shape[0] == channels]
        clean[ix] = feature(
            torch.stack([z[i] for i in ix]), torch.stack([w[i] for i in ix])[:, 0], net
        )
    sel = []
    for _, x in select_data(Source()):
        sel.extend(components(net, v) for v in x.split(12))
    sel = torch.cat(sel)
    assert len(sel) == 511
    q = np.quantile(sel[:, 0].cpu().numpy(), 0.95)
    assert abs(q - read(old(y) / "frozen.json")["thresholds"]["B3"]) < 1e-5
    return dict(
        raw=raw.cpu().numpy(),
        label=label.cpu().numpy(),
        clean=clean.cpu().numpy(),
        pairs=np.array(pairs),
        select=sel.cpu().numpy(),
    ), 10411


@torch.no_grad()
def run(device):
    locked()
    a = dict(np.load(ROOT / "plans.npz"))
    get = lru_cache(None)(arrays)
    for y in YEARS:
        net = None
        for name, d, idx in pieces(y, a):
            root = folder(y) / name
            try:
                root.mkdir(parents=True)
            except FileExistsError:
                if not (
                    name == "source"
                    and "--resume-source" in sys.argv
                    and not (root / "done.json").exists()
                ):
                    continue
            start = time.monotonic()
            if net is None:
                net = Endpoint(y)
                sig = state(net.m)
                graphs = {}
            torch.cuda.reset_peak_memory_stats()
            if d is None:
                result, n = source(y, net)
            else:
                records = get(d)
                ids, end, c, amp = (
                    a[d + k] for k in ("record", "end", "channel", "amp")
                )
                x = np.stack([window(records, ids[i], end[i]) for i in idx])
                yedit = x.copy()
                row = np.arange(len(idx))
                u = yedit[row, c[idx]]
                active = np.arange(-191, 1) >= a["bounds"][idx, :1]
                u += amp[idx, None] * (active & np.isfinite(u))
                yedit[row, c[idx]] = u
                assert np.isfinite(x[row, c[idx], -1]).all()
                assert np.array_equal(np.isfinite(x), np.isfinite(yedit))
                assert (a["bounds"][idx, 1] > 0).all()
                values = torch.as_tensor(np.concatenate([x, yedit]), device="cuda")
                width = x.shape[1]
                bs = 4096 // width
                if width not in graphs:

                    def f(b, model=net):
                        return components(model, b)

                    sample = values[:bs]
                    torch.testing.assert_close(
                        f(sample)[:, 0], net(sample), rtol=0, atol=0
                    )
                    graphs[width] = Replay(f, sample)
                parts = []
                for b in values.split(bs):
                    i = len(b)
                    if i < bs:
                        b = torch.cat([b, b[:1].expand(bs - i, -1, -1)])
                    parts.append(graphs[width](b)[:i])
                raw = torch.cat(parts)
                assert raw.isfinite().all()
                result = dict(
                    idx=idx, values=raw.cpu().numpy().reshape(2, len(idx), -1)
                )
                n = len(values)
            assert sig == state(net.m)
            path = root / "bank.npz"
            np.savez(path, **result)
            doc = dict(
                seed=y,
                name=name,
                network=sig,
                n=n,
                gpu=device,
                sha=digest(path),
                lock=digest(ROOT / "lock.json"),
                seconds=time.monotonic() - start,
                peak=torch.cuda.max_memory_allocated(),
            )
            write(root / "done.json", doc)
            print(y, name, n, round(doc["seconds"], 2))
        del net
    print("complete", device)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(int(sys.argv[1]))
