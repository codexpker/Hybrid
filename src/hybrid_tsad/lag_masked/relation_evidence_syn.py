"""Run the same real-source models, without synthetic fitting. Roles only for evaluation."""

import time
import sys
import numpy as np
import pandas as pd
import torch
from . import guided_synthetic as g
from .guided_metrics import compare
from .relation_evidence_train import SEEDS, OUT, branch, feature, json
from .generic_structure import get


@torch.no_grad()
def run(seed):
    start = time.monotonic()
    cfg = json.loads((OUT / f"{seed}_S.json").read_text())
    models = {name: get("real", name, seed, "G")[0] for name in ("Time", "Own", "FrFT")}
    masks = g.evaluation_masks(8, "cuda")
    pred = []
    dest = OUT / "mechanism"
    dest.mkdir(exist_ok=True)

    def score(x, order, record=False):
        vals = []
        for a in range(0, len(x), 128):
            z = torch.tensor(x[a : a + 128], device="cuda", dtype=torch.float32)
            p = torch.tensor(order[a : a + 128], device="cuda")
            f = feature(z, local=True).cpu().numpy()
            if a == 0:
                np.testing.assert_allclose(
                    feature(z).cpu().numpy(), np.sqrt((f * f).mean(1)), atol=2e-5
                )
            rel = branch(f, cfg)
            sys = branch(np.sqrt((f * f).mean(1)), cfg)
            idx = np.arange(len(z)), order[a : a + 128, 4]
            scores = {}
            for name, m in models.items():
                out = [m(z, h[None].expand(len(z), -1, -1), loss=False) for h in masks]
                s = (
                    torch.stack([t["local"][:, :, -1, -1] for t in out])
                    .mean(0)
                    .cpu()
                    .numpy()
                )
                scores[name] = np.stack([s[idx], s.mean(1)], 1)
                if record:
                    hats = torch.stack(
                        [t["reconstruction"].flatten(-2) for t in out], 1
                    )
                    stats = g.detail(
                        z.mT, hats, p, masks.repeat_interleave(16, -1), lag
                    )
                    moments[name].append(stats.cpu().numpy())
            scores["Relation"] = np.stack([rel[idx], sys], 1)
            scores["E-S"] = scores["Time"] + cfg["k"] * scores["Relation"]
            init = dict(cfg, weights=[0.25] * 4)
            uniform = np.stack(
                [branch(f, init)[idx], branch(np.sqrt((f * f).mean(1)), init)], 1
            )
            scores["Uniform"] = scores["Time"] + cfg["k"] * uniform
            vals.append(np.stack(list(scores.values()), 1))
        return np.concatenate(vals)

    g.timing.BANKS = (*g.timing.BANKS, ("confirm", 2026135000, 2026136000))
    g.timing.CLEAN = (*g.timing.CLEAN, 2026137000)
    names = ["Time", "Own", "FrFT", "Relation", "E-S", "Uniform"]
    cal = np.concatenate([score(*g.sample("cal", i)) for i in range(6)])
    cut = np.sort(cal, 0)[int(np.ceil(0.95 * (len(cal) + 1))) - 1]
    rows = []
    for k, (lag, sigma) in enumerate(g.STRATA):
        key = dict(lag=lag, noise=sigma, seed=seed)

        def report(kind, bank, normal, anomaly):
            for i, name in enumerate(names):
                for j, level in enumerate(("local", "system")):
                    rows.append(
                        dict(
                            **key,
                            method=name,
                            level=level,
                            experiment=kind,
                            bank=bank,
                            **compare(normal[:, i, j], anomaly[..., i, j], cut[i, j]),
                        )
                    )

        moments = {name: [] for name in models}
        x, p = g.batch(65000000 + k * 100000, 1024, k)
        normal = score(x, p, True)
        for name, pieces in moments.items():
            sums = np.concatenate(pieces).sum(0, dtype=float)
            for status, (n, s, ss, y, xy, _, err) in zip(
                ("visible", "hidden"), sums.reshape(2, 7)
            ):
                pred.append(
                    dict(
                        **key,
                        method=name,
                        driver=status,
                        rmse=np.sqrt(err / n),
                        slope=(xy - s * y / n) / (ss - s * s / n),
                        count=n,
                    )
                )
        data = dict(normal=normal, cut=cut)
        for tag, mult, length in [("weak", 0.35, 8), ("control", 1.0, 32)]:
            edits = np.stack(
                [
                    score(g.edit(x, p[:, [0, 4]], sign * mult * sigma, length), p)
                    for sign in [1, -1]
                ]
            )
            data[tag] = edits
            report(tag, -1, normal, edits)
            for i, sign in enumerate(["+", "-"]):
                report(tag + sign, -1, normal, edits[i])
        for bank in range(3):
            cells, perm, *_ = g.timing.inputs(bank, lag, sigma)
            c = np.stack([score(z, perm.argsort(1)) for z in cells[:4]])
            data["timing" + str(bank)] = c
            report("timing", bank, np.concatenate(c[:2]), np.concatenate(c[2:]))
        np.savez_compressed(dest / f"controlled{seed}_{k}.npz", **data)
        print(seed, k, time.monotonic() - start)
    pd.DataFrame(rows).to_csv(dest / f"syn{seed}.csv", index=False)
    pd.DataFrame(pred).to_csv(dest / f"prediction{seed}.csv", index=False)


if __name__ == "__main__":
    run(SEEDS[int(sys.argv[1])])
