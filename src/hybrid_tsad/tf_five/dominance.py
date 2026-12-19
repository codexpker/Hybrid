"""Frozen SMD-U gradient attribution. No optimizer. All 32,000 positions, grouped by machine."""

import sys, time, os, fcntl
from itertools import product
import numpy as np
import torch
from .adapt import Detector, Slots, state_id, relation, grad, captured
from .plan import SEEDS, PARENTS, ROOT, write, read, digest
from .register import Pool


def one(k, p, a, s, groups, path):
    start = time.time()
    net = Detector(k, p, a)
    init = state_id(net)
    params = net.allow("graph")

    def run(b, weight):
        losses, _ = relation(net, b)
        return (grad((losses * weight).sum(), params),)

    cache = {}
    rows = []
    for i, name in enumerate(groups):
        ids = s.order[s.group == i]
        acc = []
        for j in range(0, len(ids), 32):
            q = ids[j : j + 32]
            z = np.resize(q, 32)
            b = torch.from_numpy(s.x(z)).cuda()
            mask = (torch.arange(32, device="cuda") < len(q)).float()
            acc.append(captured(cache, 32, run, b, mask)[0])
        rows.append(torch.stack(acc).double().sum(0) / 32000)
    mat = torch.stack(rows)
    norms = mat.norm(dim=-1)
    total = mat.sum(0)
    shares = norms / norms.sum()
    projection = (mat @ total) / total.square().sum()
    assert abs(projection.sum().item() - 1) < 1e-9 and state_id(net) == init
    rec = [
        dict(
            parent=p,
            seed=k,
            arm=a,
            name=name,
            n=int((s.group == i).sum()),
            norm=float(norms[i]),
            norm_share=float(shares[i]),
            projection=float(projection[i]),
            total=float(total.norm()),
        )
        for i, name in enumerate(groups)
    ]
    write(
        path,
        dict(
            rows=rec,
            hash=init,
            start=start,
            seconds=time.time() - start,
            device=os.getenv("CUDA_VISIBLE_DEVICES"),
        ),
    )
    print(k, p, a, time.time() - start, flush=True)


def main():
    assert read(ROOT / "sealed.json")["trained"] == digest(ROOT / "trained.json")
    s = Slots("SMD-U")
    groups = Pool("SMD").names
    folder = ROOT / "contributions"
    folder.mkdir(exist_ok=True)
    for k, a, p in product(SEEDS, ("Z", "SMD-U"), PARENTS):
        if a == "Z" and p in ("B", "D"):
            continue
        file = folder / f"{k}_{p}_{a}.json"
        with file.with_suffix(".pid").open("a") as fd:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if not file.exists():
                one(k, p, a, s, groups, file)


def report():
    from .real import save

    rows = []
    runs = []
    for path in sorted((ROOT / "contributions").glob("*.json")):
        res = read(path)
        items = res.pop("rows")
        runs.append(dict(job=path.stem, **res))
        rows.extend(items)
        p = items[0]["parent"]
        if items[0]["arm"] == "Z" and p in ("A", "C"):
            rows.extend([dict(t, parent={"A": "B", "C": "D"}[p]) for t in items])
    assert len(rows) == 840 and len(runs) == 24
    save("device_gradient", rows)
    save("device_gradient_cost", runs)


if __name__ == "__main__":
    if "report" in sys.argv:
        report()
    else:
        main()
