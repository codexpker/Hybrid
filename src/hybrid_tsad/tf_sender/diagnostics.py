"""Known channel indices only used at generation or after scoring."""

import sys
import time
import torch
import numpy as np
import pandas as pd
from ..conditional_response.diagnostics import (
    local,
    samples,
    finish,
    mechanism,
    holdout,
)
from ..tf_balance.sampling import grid, background, CONFIG
from .train import ROOT, load


def controls():
    i = -1
    for kind, x, m in samples(None, 2):
        if kind == "normal":
            i += 1
        if kind.startswith(("alone_", "joint_")):
            yield (
                x,
                m,
                i,
                1 if kind.endswith("positive") else -1,
                "shift",
                ("R" if kind.startswith("alone") else "J"),
            )
    rng = np.random.default_rng(CONFIG["ramp"])
    for i in range(256):
        x, m = background(None, rng, 2)
        amp = rng.uniform(2, 6)
        for sign in (1, -1):
            for name, row in zip("NJRD", grid(x, m, -23, sign * amp, 16)):
                yield row[0], m, i, sign, "ramp", name


@torch.no_grad()
def controlled(net, dest, start):
    rows = []
    data = list(controls())
    for j in range(0, len(data), 256):
        block = data[j : j + 256]
        x = torch.as_tensor(np.stack([t[0] for t in block]), device="cuda")
        o, r = net._run(x, x.isfinite(), diagnostic=True)
        v = torch.cat([o["system"][:, None], local(o)], 1).cpu().numpy()
        ids = torch.stack([r.ok, r.sender, r.lag], -1).cpu().numpy()
        for s, z, (_, m, i, sign, task, cell) in zip(v, ids, block):
            d, a = m["d"], m["r"]
            ok, sender, lag = z[a]
            rows.append(
                dict(
                    task=task,
                    position=i,
                    sign=sign,
                    cell=cell,
                    system=s[0],
                    local=s[a + 1],
                    driver=s[d + 1],
                    hit=bool(ok and sender == d),
                    exact=bool(ok and sender == d and lag == m["lag"]),
                    usable=bool(ok and sender == d and lag <= 16),
                    **{
                        f"l{k}": t
                        for k, t in enumerate(
                            s[1:][[a, d] + [q for q in range(8) if q not in (a, d)]]
                        )
                    },
                )
            )
    pd.DataFrame(rows).to_csv(dest / "controlled.csv", index=False)
    finish(dest, "controlled", start)


def run(mode):
    start = time.monotonic()
    dest = ROOT / mode
    dest.mkdir(exist_ok=True)
    m = load(mode)
    if not (dest / "controlled.json").exists():
        controlled(m, dest, start)
    if mode == "TF":
        return
    for fn in (mechanism, holdout):
        if not (dest / (fn.__name__ + ".json")).exists():
            torch.cuda.reset_peak_memory_stats()
            fn(m, dest, time.monotonic(), "TF")


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(sys.argv[1])
