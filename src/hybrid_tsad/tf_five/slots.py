"""Use the original V7 numeric-only plans. Replace unusable slots within group only."""

import sys
import numpy as np
import torch
from ..tf_mixed import common as old
from ..tf_mixed.schedule import arrays, window
from .plan import ROOT, read, sha, write, digest
from .relation import valid_slots
from .training import captured


class Slots:
    def __init__(self, arm, planned=True):
        self.arm = arm
        self.prefix = d = arm.split("-")[0] if arm != "S" else "extra"
        lock = old.locked()
        assert lock["plans"] == read(ROOT / "lock.json")["slots"]
        a = np.load(old.ROOT / "plans.npz")
        self.arr = arrays(d)
        self.ids, self.ends, self.group = [
            a[d + key] for key in ("record", "end", "domain")
        ]
        self.path = ROOT / "slots" / arm
        self.order = np.arange(32000)
        if planned:
            self.info = read(self.path / "done.json")
            self.order = np.load(self.path / "index.npy")
            assert sha(self.order.tobytes()) == self.info["sha"]
            assert np.array_equal(self.group, self.group[self.order])

    def x(self, idx):
        return np.stack([window(self.arr, self.ids[j], self.ends[j]) for j in idx])

    def batches(self, i):
        ix = self.order[i * 16 : i * 16 + 16]
        if self.arm == "S":
            for g in (0, 1):
                idx = ix[self.group[ix] == g]
                for j in range(0, len(idx), 8):
                    q = idx[j : j + 8]
                    b = self.x(q)
                    yield (
                        len(q),
                        torch.from_numpy(
                            b
                            if len(q) == 8
                            else np.concatenate([b, np.repeat(b[:1], 8 - len(q), 0)])
                        ).cuda(),
                    )
        else:
            yield 16, torch.from_numpy(self.x(ix)).cuda()


@torch.no_grad()
def plan(arm):
    s = Slots(arm, False)
    s.path.mkdir(parents=True, exist_ok=True)
    cache = {}
    counts = np.zeros(len(s.order), dtype="int64")
    groups = {}

    def work(x):
        return (valid_slots(x),)

    for g in np.unique(s.group):
        ids = np.flatnonzero(s.group == g)
        for a in range(0, len(ids), 64):
            part = ids[a : a + 64]
            x = s.x(part)
            b = torch.from_numpy(
                np.concatenate([x, np.repeat(x[:1], 64 - len(part), 0)])
            ).cuda()
            counts[part] = (
                captured(cache, b.shape[1], work, b)[0][: len(part)].cpu().numpy()
            )
        valid = ids[counts[ids] > 0]
        empty = ids[counts[ids] == 0]
        if len(valid):
            s.order[empty] = valid[np.searchsorted(valid, empty) % len(valid)]
        chosen = s.order[ids]
        groups[int(g)] = dict(
            slots=len(ids),
            valid=len(valid),
            empty=len(empty),
            replaced=len(empty) if len(valid) else 0,
            distinct=len(set(zip(s.ids[chosen], s.ends[chosen]))),
            before=len(set(zip(s.ids[ids], s.ends[ids]))),
            positions=int(counts[chosen].sum()),
            channels=x.shape[1],
        )
    print(arm, groups)
    np.save(s.path / "index.npy", s.order)
    write(
        s.path / "done.json",
        dict(
            arm=arm,
            groups=groups,
            sha=sha(s.order.tobytes()),
            positions=sha(np.stack([s.ids, s.ends], -1)[s.order].tobytes()),
            lock=digest(ROOT / "lock.json"),
        ),
    )


if __name__ == "__main__":
    plan(sys.argv[1])
