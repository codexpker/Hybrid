"""Extract each FIT stream once per seed, in the original batch shapes."""

import sys, time, os, hashlib
import torch
from ..tf_five.training import captured, save
from ..tf_five.adapt import state_id
from .model import parent, extract, statistics
from .plan import ROOT, FIT, read, digest, write, SRC


@torch.no_grad()
def run(k, role):
    start = time.time()
    key = FIT[int(role[-1])]
    d = ROOT / f"cache/{k}/{role}"
    d.mkdir(exist_ok=True, parents=True)
    if (d / "done.json").exists():
        return
    a = read(ROOT / "lock.json")["source"][str(key)]
    source = ROOT / f"{key}.pt"
    assert digest(source) == a["file"]
    data = torch.load(source, map_location="cpu", weights_only=True)
    n = parent(k)
    initial = state_id(n)
    cache = {}
    normal = []
    values = []
    h = hashlib.sha256()
    for i, (x, ids) in enumerate(data):
        h.update(x.numpy().tobytes())
        b = x.cuda()
        z = captured(cache, tuple(b.shape), lambda x: extract(n, x), b)
        assert z[2].any((1, 2)).all() and all(t.isfinite().all() for t in z)
        if i < 5:
            assert torch.equal(n(b), z[0][:, 0])
        if role == "H0" and i % 5 < 2:
            normal.append(tuple(t[::3].cpu().numpy() for t in (z[0], z[3])))
        values.append((*[t.cpu() for t in z], ids))
        if i % 300 == 0:
            print(k, role, i, time.time() - start, flush=True)
    assert len(data) == 1200 and h.hexdigest() == a["sha"] and state_id(n) == initial
    save(d / "data.pt", values)
    write(
        d / "done.json",
        dict(
            seed=k,
            role=role,
            stats=statistics(normal) if normal else None,
            device=os.getenv("CUDA_VISIBLE_DEVICES"),
            start=start,
            seconds=time.time() - start,
            sha=digest(d / "data.pt"),
            frozen=initial,
            source=a["sha"],
            code=digest(SRC / "model.py"),
            registration=digest(ROOT / "lock.json"),
        ),
    )


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
