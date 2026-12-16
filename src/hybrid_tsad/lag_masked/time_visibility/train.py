"""Same Normal continuation, changing peer information only."""

import sys
import json
from time import monotonic
import torch
from ..balanced_interaction import train as original
from ..balanced_interaction.design import Cell, info, digest
from ..innovation_model import Joint
from ..data import write
from .freeze import ROOT
from .path import opened


class FullPeers(Joint):
    def forward(self, x, mask, loss=True):
        if self.training:
            # Original dropout RNG trace on zeros only, never a training forward.
            assert not loss and not x.any()
            return super().forward(x, mask, loss=False)
        return opened(self, x, mask, loss=loss)


def train(kind, seed):
    c = Cell(kind, seed, "Normal")
    ref = info(c.work / "done.json")
    assert c.identity() == ref["checkpoint"] and ref["plan"] == c.parent["plan"]
    assert (ROOT / c.tag.rsplit("_", 1)[0].replace("_", "") / "complete.csv").exists()
    work = ROOT / "train" / kind / str(seed)
    work.mkdir(parents=True, exist_ok=False)
    src = original.source(c)
    m = original.initial(c)
    m.__class__ = FullPeers
    opt = original.tr.optimizer(m)
    assert not opt.state
    start = monotonic()
    with (work / "curve.jsonl").open("x") as log:
        for step in range(2000):
            opt.zero_grad(set_to_none=True)
            row = original.ordinary(m, src, step, seed)
            grad = float(
                torch.nn.utils.clip_grad_norm_(
                    m.parameters(), 1.0, error_if_nonfinite=True
                )
            )
            opt.step()
            if step == 0 or (step + 1) % 100 == 0:
                row.update(step=step + 1, grad=grad, seconds=monotonic() - start)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                print(row, flush=True)
    meta = dict(
        kind=kind,
        seed=seed,
        objective="Normal",
        peer_information="complete",
        parent=c.parent["sha256"],
        plan=c.parent["plan"],
        reference=ref["checkpoint"],
    )
    end = work / "final.pt"
    original.E.save(end, m, opt, 2000, **meta)
    write(
        work / "done.json",
        dict(
            **meta,
            steps=2000,
            path=end.as_posix(),
            checkpoint=digest(end),
            code=original.E.CODE_SHA,
            curve=digest(log.name),
            seconds=monotonic() - start,
            peak=torch.cuda.max_memory_allocated(),
        ),
    )


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]))
