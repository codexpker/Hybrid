"""All-channel accounting on the archived records. Generator identities are evaluator-only."""

from pathlib import Path
import math, time
import numpy as np
import pandas as pd
import torch
from .operating_state import parent, SEEDS
from .operating_adapt import calibration
from .operating_probe import regime
from .anchored_probe import records
from .train import digest, write

OUT = Path("results/receiver_coherent")


def banks():
    platform, affected, perm = regime(721031, 96, identities=True)
    for end in (120, 191):
        for view, x in platform.items():
            yield (
                "platform",
                end,
                8,
                0.1,
                view,
                x[:, end - 71 : end + 1],
                perm,
                affected,
            )
    for lag in (4, 8, 16):
        for noise in (0.04, 0.4):
            for view in ("clean", "propagated", "delay", "weak"):
                x, ids = records(680001, 96, lag, noise, view)
                yield "lag", 191, lag, noise, view, x, ids.argsort(-1), ids[:, 4]


@torch.no_grad()
def run(arm, destination=OUT):
    start = time.monotonic()
    folder = destination / "traces" / arm
    folder.mkdir(parents=True, exist_ok=True)
    saved = folder / "manifest.json"
    if saved.exists():
        import json

        entries = json.loads(saved.read_text())["records"]
        parents = {seed: parent(arm, seed)[1] for seed in SEEDS}
        if (
            len({e["file"] for e in entries}) == len(SEEDS) * (2 * 3 + 3 * 2 * 4)
            and all(
                e["parent"] == parents[int(e["file"].split("_")[0])]
                and digest(folder / e["file"]) == e["sha256"]
                for e in entries
            )
            and (destination / f"{arm}_receivers.csv.gz").exists()
        ):
            return
    rows = []
    manifest = []
    for seed in SEEDS:
        model, sha = parent(arm, seed)
        scale = calibration(arm, seed, "source")
        clean = {}
        for bank, end, lag, noise, view, x, perm, affected in banks():
            if arm == "response_adaptive":
                f, d, v, p, _, edges = model.components(x, diagnostics=True)
                state, role, lv = f[:3]
                coeff = model.coefficients(f)
                level = coeff[..., 0]
                origin = lv[..., 0]
                response = (coeff[..., 1:, None] * v).sum(-2)
                # Put the sender at its model-implied level for this receiver's state.
                # Keep original identities, slopes, weights and leverage fixed.
                normal = []
                for ix, cur, slope, risk, var, lev, reliability in edges:
                    loading = lv[..., 1:].gather(1, ix.expand(-1, -1, 4))
                    normal.append(reliability * slope * (loading * state).sum(-1, True))
                substitution = (coeff[..., 1:, None] * torch.stack(normal, -2)).sum(-2)
            else:
                out = model.physical(x, diagnostics=True)
                mu, p, origin, level, d, response, substitution = out
            mu = d + level[..., None] + response
            y = x[:, 64:].mT
            err = y - mu
            q = (err[..., None, :] @ p @ err[..., None])[..., 0, 0]
            ev = (q / 8).log1p() / scale
            k = math.ceil(math.sqrt(q.shape[-1]))
            top = torch.zeros_like(ev, dtype=torch.bool).scatter_(
                -1, ev.topk(k, dim=-1).indices, True
            )
            key = (bank, end, lag, noise)
            if view == "clean":
                clean[key] = (y, level, response, mu, p)
            cy, cl, cp, cm, cleanp = clean[key]
            fixed_q = (err[..., None, :] @ cleanp @ err[..., None])[..., 0, 0]
            path = folder / f"{seed}_{bank}_{end}_{lag}_{noise}_{view}.npz"
            arrays = dict(
                observation=y,
                origin=origin,
                state_level=level,
                peer_dc=response.mean(-1),
                centered_peer=response - response.mean(-1, True),
                own=d,
                prediction=mu,
                residual=err,
                precision=p,
                q=q,
                selected=top,
                contribution=top * ev / k,
                system=ev.topk(k).values.mean(-1),
                normal_substitution=substitution,
                identity=perm,
                affected=affected,
            )
            np.savez_compressed(path, **{n: z.cpu().numpy() for n, z in arrays.items()})
            manifest.append(dict(file=path.name, parent=sha, sha256=digest(path)))
            dc = lambda z: z.mean(-1)
            frame = dict(
                role=np.where(perm.cpu().numpy().ravel() < 4, "driver", "follower"),
                affected=(
                    torch.arange(x.shape[-1], device=x.device) == affected[:, None]
                )
                .flatten()
                .cpu(),
                record=np.repeat(np.arange(len(x)), x.shape[-1]),
                column=np.tile(np.arange(x.shape[-1]), len(x)),
            )
            for n, z in dict(
                origin=origin,
                state_level=level,
                peer_dc=dc(response),
                centered_rms=(response - dc(response)[..., None])
                .square()
                .mean(-1)
                .sqrt(),
                predicted=dc(mu),
                residual=dc(err),
                dx=dc(y - cy),
                dstate=level - cl,
                dpeer=dc(response - cp),
                dmu=dc(mu - cm),
                unexplained=dc(y - cy - mu + cm),
                residual_mse=err.square().mean(-1),
                precision_trace=p.diagonal(dim1=-1, dim2=-2).mean(-1),
                energy=q,
                clean_precision_energy=fixed_q,
                local=ev,
                selected=top,
                contribution=top * ev / k,
                substitution_mean=dc(substitution),
            ).items():
                frame[n] = z.flatten().cpu().numpy()
            rows.append(
                pd.DataFrame(frame).assign(
                    seed=seed, bank=bank, end=end, lag=lag, noise=noise, view=view
                )
            )
    frame = pd.concat(rows, ignore_index=True)
    frame.to_csv(destination / f"{arm}_receivers.csv.gz", index=False)
    summary = (
        frame.assign(
            abs_dx=lambda x: x.dx.abs(),
            abs_dmu=lambda x: x.dmu.abs(),
            abs_error=lambda x: x.unexplained.abs(),
            abs_state=lambda x: x.dstate.abs(),
            abs_peer=lambda x: x.dpeer.abs(),
            abs_substitution=lambda x: x.substitution_mean.abs(),
        )
        .groupby(
            ["seed", "bank", "end", "lag", "noise", "view", "role"], as_index=False
        )
        .mean(numeric_only=True)
    )
    summary.to_csv(destination / f"{arm}_roles.csv", index=False)
    write(
        folder / "manifest.json",
        dict(seconds=time.monotonic() - start, records=manifest),
    )


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
