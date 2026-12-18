"""Frozen diagnostics. Truth IDs are used only after network scoring."""

import time
import sys
import numpy as np
import pandas as pd
import torch
from ..conditional_local.evaluate import Score, g
from ..conditional_local_events.holdout import draw
from ..lag_masked.data import write, digest
from .train import ROOT, load, Source


def local(o):
    return o["local"].logsumexp(-1) - np.log(4)


def finish(dest, job, start):
    path = dest / (job + ".csv")
    meta = dict(
        seconds=time.monotonic() - start,
        peak_bytes=torch.cuda.max_memory_allocated(),
        sha=digest(path),
    )
    write(path.with_suffix(".json"), meta)
    print(job, meta)


@torch.no_grad()
def mechanism(model, dest, start, mode):
    timing = g.timing
    timing.CLEAN = (*timing.CLEAN[:2], 2026137000)
    timing.BANKS = (*timing.BANKS[:2], ("confirm", 2026135000, 2026136000))
    rows = []
    for k, (lag, sig) in enumerate(g.STRATA):
        for bank in range(3):
            cells, perm, *_ = timing.inputs(bank, lag, sig)
            order = perm.argsort(1)
            ids = torch.as_tensor(order[:, 4], device="cuda")
            ix = torch.arange(len(ids), device="cuda")
            for c, name in enumerate(("EE", "LL", "EL", "LE")):
                x = torch.as_tensor(cells[c], device="cuda").mT.contiguous()
                out, r = model._run(x, x.isfinite(), diagnostic=True)
                rec = local(out)[ix, ids].cpu().numpy()
                sys_score = out["system"].cpu().numpy()
                cols = {}
                if mode == "TF":
                    # Each sample uses its original edge and all original pathways.
                    other = torch.as_tensor(cells[3 - c], device="cuda").mT.contiguous()
                    swapped, rr = model._run(
                        x, x.isfinite(), alternate=other, diagnostic=True
                    )
                    assert all(
                        torch.equal(getattr(r, f), getattr(rr, f))
                        for f in ("levels", "ok", "sender", "lag")
                    )
                    assert torch.equal(out["A"], swapped["A"])
                    for a, b in zip(out["rows"], swapped["rows"]):
                        assert torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])
                    changed = r.peer[ix, ids] != rr.peer[ix, ids]
                    cols = {
                        "swap": local(swapped)[ix, ids],
                        "valid": r.ok[ix, ids],
                        "hit_sender": r.ok[ix, ids]
                        & (
                            r.sender[ix, ids]
                            == torch.as_tensor(order[:, 0], device="cuda")
                        ),
                        "hit_lag": r.lag[ix, ids] == lag,
                    }
                    for n in (4, 8, 16, 32):
                        cols["changed" + str(n)] = (
                            changed[:, -n:].any(1) & r.ok[ix, ids]
                        )
                    cols = {a: b.cpu().numpy() for a, b in cols.items()}
                rows.append(
                    pd.DataFrame(
                        dict(
                            lag=lag,
                            sigma=sig,
                            bank=bank,
                            cell=name,
                            position=np.arange(len(x)),
                            local=rec,
                            system=sys_score,
                            **cols,
                        )
                    )
                )
        x, order = g.batch(65000000 + k * 100000, 1024, k)
        for sign in (0, 1, -1):
            data = g.edit(x, order[:, [0, 4]], sign * 0.35 * sig, 8)
            scores = []
            for block in torch.as_tensor(data, device="cuda").split(128):
                out = model(block.mT.contiguous(), block.mT.isfinite().contiguous())
                scores.append(
                    torch.cat([out["system"][:, None], local(out)], 1).cpu().numpy()
                )
            s = np.concatenate(scores)
            rows.append(
                pd.DataFrame(
                    dict(
                        lag=lag,
                        sigma=sig,
                        bank=-1,
                        cell=str(sign),
                        position=np.arange(len(s)),
                        local=s[np.arange(len(s)), order[:, 4] + 1],
                        system=s[:, 0],
                    )
                )
            )
        print("stratum", k, time.monotonic() - start)
    pd.concat(rows).to_csv(dest / "mechanism.csv", index=False)
    finish(dest, "mechanism", start)


def samples(groups, d):
    for kind, (x, _, _, meta) in draw(groups, d, 256):
        if kind == "normal":
            base = x
        yield kind, x, meta
        if kind == "legal_step":
            for sign, suffix in ((1, "positive"), (-1, "negative")):
                a = sign * abs(meta["legal_amp"])
                alone = base.copy()
                alone[meta["r"]] += 0.8 * a
                joint = alone.copy()
                joint[meta["d"]] += a
                yield "alone_" + suffix, alone, meta
                yield "joint_" + suffix, joint, meta


@torch.no_grad()
def holdout(model, dest, start, mode):
    groups = Source().groups["select"]
    rows = []
    for d, domain in enumerate(["TEP", "HAI", "synthetic"]):
        data = list(samples(groups, d))
        score = Score(model, len(data[0][1]))
        for i in range(0, len(data), score.batch):
            block = data[i : i + score.batch]
            x = torch.as_tensor(np.stack([a for _, a, _ in block]), device="cuda")
            values = score(x.mT).cpu().numpy()
            for (name, _, meta), s in zip(block, values):
                rows.append(
                    dict(
                        domain=domain,
                        kind=name,
                        system=s[0],
                        local=s[meta["r"] + 1],
                        sigma=meta["sigma"],
                    )
                )
    df = pd.DataFrame(rows)
    df["position"] = df.groupby(["domain", "kind"]).cumcount()
    assert df.groupby(["domain", "kind"]).size().eq(256).all()
    df.to_csv(dest / "holdout.csv", index=False)
    finish(dest, "holdout", start)


if __name__ == "__main__":
    start = time.monotonic()
    torch.set_num_threads(1)
    mode, job = sys.argv[1:]
    dest = ROOT / mode
    dest.mkdir(exist_ok=True, parents=True)
    assert not (dest / (job + ".json")).exists()
    {"mechanism": mechanism, "holdout": holdout}[job](load(mode), dest, start, mode)
