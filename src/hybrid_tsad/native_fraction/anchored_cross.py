"""Frozen mean/precision crossover in physical observation units, and normal calibration."""

import json
import sys
import time
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
import torch
from .receiver_model import parent
from .receiver_score import simple
from .train import ROOT, batches, write, digest
from .revision_tail import reference, groups
from .reference_score import local, pool
from ..left_smd28_author import bindings

OUT = Path("results/anchored_receiver")
COMBOS = ("net_net", "net_simple", "simple_net", "simple_simple")


def packed(q, ls):
    return torch.stack([q, q * 0, q * 0, q * 0, ls], -1).cpu().numpy()


def info(x, normal=False):
    h, y = x.transpose(1, 2).split((64, 8), -1)
    m, var = simple("source")
    mu, s, p, *_ = parent("endpoint", 2025)[0].conditional(x)
    ls = (h.var(-1, correction=0) + 0.01).log() / 2
    b = torch.bucketize(ls.contiguous(), m.cuts)
    means = {"net": mu, "simple": m.normal_mean(h, h[..., -1:])}
    netprec = p / s[..., None].square()
    result = {}
    for k in COMBOS:
        a, v = k.split("_")
        r = y - means[a]
        if v == "simple":
            q = r.square().sum(-1) / var[b]
            pv = var[b][..., None].expand_as(r)
        else:
            q = (r.unsqueeze(-2) @ netprec @ r.unsqueeze(-1))[..., 0, 0]
            if normal:
                pv = torch.linalg.inv(netprec).diagonal(dim1=-2, dim2=-1)
        result[k] = (packed(q, ls), r, pv if normal else None)
    return result


def fit_refs(calc, keys):
    rng = np.random.default_rng(34027)
    sample = {k: [] for k in keys}
    for _ in range(32):
        for x in batches(groups("source")["fit"], rng, 32):
            z = calc(x)
            ix = rng.integers(x.shape[-1], size=(len(x), 32))
            for k in keys:
                sample[k].append(np.take_along_axis(z[k][0], ix[..., None], axis=1))
    return {k: reference(np.concatenate(f)) for k, f in sample.items()}


@lru_cache(1)
def refs():
    return fit_refs(info, COMBOS)


def normals():
    for dom in ["PSM", "SWAT", "SMD", "source"]:
        for group, records in enumerate(groups(dom)["select"]):
            for i, record in enumerate(records):
                starts = np.unique(
                    np.linspace(
                        0, len(record) - 72, min(96, len(record) // 72), dtype=int
                    )
                )
                if not len(starts):
                    continue
                name = (
                    list(bindings(Path.cwd()))[i]
                    if dom == "SMD"
                    else f"{dom}-{group}-{i}"
                )
                yield (
                    name,
                    torch.as_tensor(
                        record[starts[:, None] + np.arange(72)],
                        device="cuda",
                        dtype=torch.float32,
                    ),
                )


def diagnostics():
    rows = []
    contributions = []
    for name, x in normals():
        for key, (z, r, pv) in info(x, True).items():
            ref = refs()[key]
            e = local(z, ref)
            n = int(np.ceil(np.sqrt(e.shape[1])))
            top = np.argsort(-e, kind="stable", axis=1)[:, :n]
            chosen = np.zeros_like(e, dtype=bool)
            np.put_along_axis(chosen, top, True, axis=1)
            for c in range(e.shape[1]):
                contributions.append(
                    (
                        name,
                        key,
                        c,
                        len(x),
                        int(chosen[:, c].sum()),
                        float((e[:, c] * chosen[:, c]).mean() / n),
                    )
                )
            binid = np.searchsorted(ref["cuts"], z[..., 4], side="right")
            for j in range(4):
                ix = binid == j
                if not ix.any():
                    continue
                er = r.cpu().numpy()[ix]
                var = pv.cpu().numpy()[ix]
                rows.append(
                    (
                        name,
                        key,
                        j,
                        len(er),
                        np.mean(er**2),
                        np.mean(var),
                        np.mean(abs(er) <= 1.64485363 * np.sqrt(var)),
                        np.mean(z[..., 0][ix]),
                        np.mean(e[ix]),
                    )
                )
    pd.DataFrame(
        rows,
        columns="record combo scale_bin receivers mse variance coverage90 energy evidence".split(),
    ).to_csv(OUT / "normal_cross.csv", index=False)
    pd.DataFrame(
        contributions,
        columns="record combo receiver windows top_count system_contribution".split(),
    ).to_csv(OUT / "normal_top.csv", index=False)


def bank(path, inp, variant, seed, parent_sha, scorer, names, ref=None, panels=None):
    tic = time.monotonic()
    identity = json.loads((inp / "identity.json").read_text())
    x = torch.as_tensor(np.load(inp / "numeric.npy"), device="cuda")
    p = (
        identity["panels"]
        if panels is None
        else {k: identity["panels"][k] for k in panels}
    )
    lo = min(a for a, b in p.values())
    hi = max(b for a, b in p.values())
    scores = {}
    for a in range(lo, hi, 256):
        b = min(hi, a + 256)
        w = x[
            torch.arange(a, b, device=x.device)[:, None]
            - identity["origin"]
            + torch.arange(-71, 1, device=x.device)
        ]
        result = scorer(w)
        for k in names:
            for panel, (start, end) in p.items():
                i, j = max(a, start), min(b, end)
                if j > i:
                    scores.setdefault(k + "_" + panel, []).append(
                        result[k][i - a : j - a]
                    )
    path.mkdir(parents=True, exist_ok=True)
    arr = {k: np.concatenate(v) for k, v in scores.items()}
    assert all(
        np.isfinite(s).all()
        and len(s) == p[k.rsplit("_", 1)[1]][1] - p[k.rsplit("_", 1)[1]][0]
        for k, s in arr.items()
    )
    np.savez_compressed(path / "scores.npz", **arr)
    write(
        path / "receipt.json",
        dict(
            task=inp.name,
            variant=variant,
            seed=seed,
            parent=parent_sha,
            input=identity,
            bank=digest(path / "scores.npz"),
            seconds=time.monotonic() - tic,
            ref=ref,
        ),
    )


@torch.no_grad()
def main(i):
    OUT.mkdir(parents=True, exist_ok=True)
    if i == 0:
        diagnostics()
    ref = refs()

    def score(x):
        return {k: pool(local(z[0], ref[k])) for k, z in info(x).items()}

    for inp in sorted((ROOT / "inputs").iterdir())[i::4]:
        path = OUT / "banks" / inp.name / "crossover"
        if not (path / "receipt.json").exists():
            bank(
                path,
                inp,
                "cross",
                2025,
                parent("endpoint", 2025)[1],
                score,
                COMBOS,
                ref,
            )


if __name__ == "__main__":
    main(int(sys.argv[1]))
