"""Generate paired score banks for independent normals, weak changes and timing."""

import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import propagation_timing as timing
from .data import digest, write
from .guided_score import extract_fixed, fit, quantile, score, system
from .guided_train import OUT, Guided
from .interval_relation import batch, sample, setup, source
from .interval_relation_bank import STRATA, detail, edit, evaluation_masks
from .model import LAGS


def network(name, seed):
    if name in ("oracle", "regression"):
        return name, None
    m = source(Path("results"), seed)
    if name == "frozen":
        from .weak_readout import SHA

        return m, SHA[seed]
    if name == "B0":
        w = Path("tmp/interval_relation16/out") / str(seed) / "selected.pt"
    else:
        w = OUT / "syn" / name / str(seed) / "selected.pt"
        m = Guided(name).cuda().eval()
    m.load_state_dict(torch.load(w, weights_only=False, map_location="cpu")["model"])
    return m, digest(w)


def attention(x, m, order, masks, lag):
    # Mean band attention for the hidden receiver, end patch. Synthetic identity
    # is applied after prediction. Compare with the same valid non-self pool.
    i = torch.arange(len(x), device=x.device)
    d, f = order[:, 0], order[:, 4]
    truth = d * 7 + LAGS.index(lag)
    out = []
    for mask in masks:
        mask = mask[None].expand(len(x), -1, -1)
        view = torch.where(mask[i, f, -1, None, None], mask, ~mask)
        _, info = m.view(x, view, details=True)
        a = info["attention"][i, -1, :, f].mean(1)
        a = a.masked_fill(
            torch.arange(56, device=x.device)[None, :] // 7 == f[:, None], -1
        )
        avail = info["legal"][i, -1, 0, f, truth]
        best = a.argmax(1)
        out.append(
            torch.stack(
                [
                    avail,
                    avail & (best == truth),
                    avail & (best // 7 == d),
                    avail & (best % 7 == LAGS.index(lag)),
                ],
                1,
            )
        )
    return torch.stack(out).sum(0)


def collect(m, data, order, lag, diagnose=False):
    masks = evaluation_masks(8, "cuda")
    parts = []
    stats = []
    att = []
    for k in range(0, len(data), 96):
        x = torch.as_tensor(data[k : k + 96], device="cuda", dtype=torch.float32)
        p = torch.as_tensor(order[k : k + 96], device="cuda")
        v, pred = extract_fixed(x, m, masks, p, lag, diagnose)
        parts.append(v)
        if diagnose:
            stats.append(detail(x.mT, pred, p, masks.repeat_interleave(16, -1), lag))
            if not isinstance(m, str) and getattr(m, "cell", None) != "Own":
                att.append(attention(x, m, p, masks, lag))
    return tuple(map(torch.cat, zip(*parts))), [
        torch.cat(s).cpu().numpy() if s else None for s in (stats, att)
    ]


def prepare(m, role):
    blocks = [collect(m, *sample(role, k), lag)[0] for k, (lag, _) in enumerate(STRATA)]
    return tuple(torch.stack(x, 1).flatten(0, 1) for x in zip(*blocks))


@torch.no_grad()
def main(name, seed):
    folder = OUT / "mechanism" / f"{name}{seed}"
    if (folder / "done.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    setup(seed)
    m, sha = network(name, seed)
    params = fit(prepare(m, "scale"))
    data = prepare(m, "cal")
    channels = score(data, params)[0]
    # Local calibration uses a designated receiver only for the known-location table.
    receiver = np.stack([sample("cal", k)[1][:, 4] for k in range(6)], 1).reshape(-1)
    thresholds = torch.stack(
        [
            quantile(channels[torch.arange(len(channels)), :, receiver]),
            quantile(system(channels)),
        ]
    )
    torch.save(dict(params=params, threshold=thresholds), folder / "calibration.pt")
    print(name, seed, "calibrated", time.monotonic() - start, flush=True)
    timing.BANKS = (*timing.BANKS, ("confirm", 2026135000, 2026136000))
    timing.CLEAN = (*timing.CLEAN, 2026137000)
    for k, (lag, sigma) in enumerate(STRATA):
        output = dict(threshold=thresholds.cpu().numpy())
        for role in ("test", "confirm"):
            x, perm = (
                sample("test", k)
                if role == "test"
                else batch(65000000 + k * 100000, 1024, k)
            )
            output[role + "_order"] = perm
            scores = []
            for mult in (0, 1, -1):
                y = edit(x, perm[:, [0, 4]], mult * 0.35 * sigma, 8)
                diag = mult == 0 and role == "confirm"
                data, (stats, att) = collect(m, y, perm, lag, diag)
                local, audit = score(data, params, diag)
                scores.append(local.cpu().numpy())
                if diag:
                    output.update(
                        prediction=stats,
                        calibration=audit.cpu().numpy(),
                        reliability=data[1][..., 3, 9].mean(1).cpu().numpy(),
                        rmse8=data[0][..., 3].mean(1).cpu().numpy(),
                    )
                    if att is not None:
                        output.update(attention=att)
            output[role] = np.stack(scores)

        for bank in range(3):
            cells, perm, *_ = timing.inputs(bank, lag, sigma)
            order = perm.argsort(1)
            output[f"timing{bank}"] = np.stack(
                [
                    score(collect(m, x, order, lag)[0], params)[0].cpu().numpy()
                    for x in cells[:4]
                ]
            )
            output[f"receiver{bank}"] = order[:, 4]
        np.savez_compressed(folder / f"{k}.npz", **output)
        print(name, seed, k, time.monotonic() - start, flush=True)
    write(folder / "done.json", dict(model=sha, seconds=time.monotonic() - start))


if __name__ == "__main__":
    for key in sys.argv[1:]:
        name, seed = key.split(":")
        main(name, int(seed))
