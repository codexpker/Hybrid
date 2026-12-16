"""Reconstruct missing diagnostics on frozen records; preserve original banks."""

import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn.functional import cosine_similarity
from ..balanced_interaction.score import Endpoint, load
from ..time_generic_attribution.design import digest
from .. import guided_synthetic as g
from ...native_fraction.operating_probe import regime
from .path import peer_stream, opened, check

ROOT = Path(os.environ.get("TV_OUT", "results/lag_masked_time_visibility_v1"))
OLD = Path("results/lag_masked_balanced_interaction_v1/release")
FIELDS = (
    "truth prediction residual abs cosine score system_abs system_cosine system".split()
)


def support(masks, order, lag):
    # Diagnostic metadata never enters scoring.
    d, r = order[:, 0], order[:, 4]
    flags = (
        masks[:, r, -1, None]
        != masks.repeat_interleave(16, -1)[:, d, 176 - lag : 192 - lag]
    )
    return flags.transpose(0, 1)


@torch.no_grad()
def observe(model, data, order, masks, lag, mode, normal=False):
    rows = []
    sums = []
    for i in range(0, len(data), 96):
        x = torch.as_tensor(data[i : i + 96], device="cuda", dtype=torch.float32)
        ids = torch.as_tensor(order[i : i + 96], device="cuda")
        d, r = ids[:, 0], ids[:, 4]
        j = torch.arange(len(x), device="cuda")
        peer = peer_stream(model, x) if mode else None
        values = []
        moment = []
        for mask in masks:
            z = mask.expand(len(x), -1, -1)
            out = opened(model, x, z, peer=peer) if mode else model(x, z, loss=False)
            pred = out["reconstruction"].flatten(-2)
            y = x.mT
            e = y - pred
            ab = e[..., -1].abs()
            emb = model.encoder.patch_embedding
            cos = 1 - cosine_similarity(
                emb(y[..., -16:]), emb(pred[..., -16:]), dim=-1, eps=1e-8
            )
            local = out["local"][:, :, -1, -1]
            torch.testing.assert_close(ab + cos, local, atol=2e-6, rtol=1e-5)
            values.append(
                torch.stack(
                    [
                        y[j, r, -1],
                        pred[j, r, -1],
                        e[j, r, -1],
                        ab[j, r],
                        cos[j, r],
                        local[j, r],
                        ab.mean(1),
                        cos.mean(1),
                        out["score"],
                    ],
                    -1,
                )
            )
            if normal:
                visible = mask.repeat_interleave(16, -1)
                ok = visible[r, lag:] != visible[d, :-lag]
                drive = y[j, d, :-lag].double()
                h = pred[j, r, lag:].double()
                err = e[j, r, lag:].double()
                t = torch.arange(drive.size(1), device="cuda")
                # Positions always split on the ORIGINAL mask, even after opening.
                stats = torch.stack(
                    (torch.ones_like(h), drive, h, drive * drive, drive * h, err * err),
                    -1,
                )
                moment.append(
                    torch.stack(
                        [
                            stats[sel & pos].sum(0)
                            for pos in (t >= 0, t == t[-1])
                            for sel in (ok, ~ok)
                        ]
                    )
                )
        rows.append(torch.stack(values, 1))
        if normal:
            sums.append(torch.stack(moment))
    return torch.cat(rows).cpu().numpy(), torch.stack(sums).sum(
        (0, 1)
    ).cpu().numpy() if normal else None


def run(kind, seed, trained=False, *, entry=None, modes=(0, 1)):
    g.setup(2025)
    g.timing.BANKS = (*g.timing.BANKS[:2], ("confirm", 2026135000, 2026136000))
    g.timing.CLEAN = (*g.timing.CLEAN[:2], 2026137000)
    work = ROOT / ("trained" if trained else ".") / f"{kind}{seed}"
    if entry is not None:
        assert trained
        work = entry.controlled
    work.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    if entry is not None:
        m, sha = entry.net()
    elif trained:
        from .score import Case

        m, sha = Case(seed, "Candidate", kind).net()
    else:
        m, sha = load(Endpoint(kind, seed, "Normal"))
    masks = g.evaluation_masks(8, "cuda")
    tests = []
    for k in (0, 4):
        x = torch.tensor(
            g.batch(65000000 + 100000 * k, 3, k)[0], device="cuda", dtype=torch.float32
        )
        tests.append(
            dict(
                kind=kind,
                seed=seed,
                model=sha,
                mask=k,
                **check(m, x, masks[k].expand(3, -1, -1)),
            )
        )
    pd.DataFrame(tests).to_csv(work / "checks.csv", index=False)
    print("verified", tests, flush=True)
    meta = pd.read_csv(OLD / "controlled_banks.csv")
    logs = []
    for k, (lag, sig) in enumerate(g.STRATA):
        dest = work / f"{k}.npz"
        if dest.exists():
            logs.append(pd.read_csv(dest.with_suffix(".csv")).iloc[0].to_dict())
            continue
        item = meta.query(
            "kind==@kind and seed==@seed and arm=='Normal' and lag==@lag and noise==@sig"
        ).iloc[0]
        assert (
            (trained or item.model == sha)
            and digest(Path(item.base)) == item.sha256
            and digest(Path(item.strong)) == item.positive_sha
        )
        result = {}
        elapsed = np.zeros(2)
        errors = []

        def series(name, cells, order, delay, reference=None):
            result[name + "_order"] = order
            result[name + "_support"] = support(masks.cpu(), order, delay).numpy()
            for mode in modes:
                begin = time.monotonic()
                values = []
                for t, x in enumerate(cells):
                    a, mom = observe(
                        m, x, order, masks, delay, mode, name == "weak" and t == 0
                    )
                    if mom is not None:
                        result[f"mom{mode}"] = mom
                    values.append(a)
                elapsed[mode] += time.monotonic() - begin
                arr = np.stack(values)
                assert np.isfinite(arr).all()
                result[name + str(mode)] = arr
                if not trained and mode == 0 and reference is not None:
                    for lev, v in (
                        ("local", reference[:, np.arange(len(order)), order[:, 4]]),
                        ("system", reference.mean(-1)),
                    ):
                        got = arr[
                            ..., FIELDS.index("score" if lev == "local" else lev)
                        ].mean(-1)
                        errors.append(abs(got - v).max())
                        np.testing.assert_allclose(got, v, rtol=1e-5, atol=3e-6)
                        result[name + "_" + lev] = v

        with np.load(item.base) as b, np.load(item.strong) as positive:
            for bank in range(3):
                cells, perm, *_ = g.timing.inputs(bank, lag, sig)
                order = perm.argsort(1)
                np.testing.assert_array_equal(order[:, 4], b[f"receiver{bank}"])
                series(
                    f"time{bank}", cells[:4], order, lag, b[f"timing{bank}"][:, :, 0]
                )
            x, order = g.batch(65000000 + k * 100000, 1024, k)
            np.testing.assert_array_equal(order, b["confirm_order"])
            for task, n, amount, length in (
                ("weak", 1024, 0.35, 8),
                ("strong", 96, 1.0, 32),
            ):
                ref = b["confirm"][:, :n, 0].copy()
                if task == "strong":
                    ref[1:] = positive["scores"][:, :, 0]
                variants = [
                    g.edit(x[:n], order[:n, [0, 4]], sign * amount * sig, length)
                    for sign in (0, 1, -1)
                ]
                series(task, variants, order[:n], lag, ref)
            if k < 2:
                edits, r, perm = regime(g.timing.BANKS[k][2], 96, identities=True)
                order = perm.argsort(1).cpu().numpy()
                np.testing.assert_array_equal(order[:, 4], r.cpu().numpy())
                series(
                    "platform",
                    [edits[key] for key in ("clean", "propagated", "violation")],
                    order,
                    8,
                )
        np.savez_compressed(work / "partial.npz", fields=FIELDS, **result)
        row = dict(
            kind=kind,
            seed=seed,
            model=sha,
            k=k,
            lag=lag,
            noise=sig,
            bank=item.sha256,
            positive=item.positive_sha,
            masked_s=elapsed[0],
            open_s=elapsed[1],
            error=max(errors) if errors else None,
            path=dest.as_posix(),
            sha256=digest(work / "partial.npz"),
        )
        pd.DataFrame([row]).to_csv(dest.with_suffix(".csv"), index=False)
        (work / "partial.npz").replace(dest)
        logs.append(row)
        print(
            k, elapsed, max(errors, default=None), time.monotonic() - start, flush=True
        )
    pd.DataFrame(logs).to_csv(work / "complete.csv", index=False)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), "--trained" in sys.argv)
