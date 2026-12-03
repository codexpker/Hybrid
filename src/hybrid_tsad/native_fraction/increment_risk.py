"""Fixed-weight complete-forecast interventions on disjoint normal target blocks."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .operating_state import parent, SEEDS
from .coherent_state import mapping as old_map
from .revision_tail import groups

OUT = Path("results/receiver_increment")


def normal_panels():
    # Reproduce the exact selection footprint, allowing its exposure to be distinguished.
    rng = np.random.default_rng(88201)
    for dom, records in enumerate(groups("source")["select"]):
        used = [np.zeros(len(r), bool) for r in records]
        for _ in range(64):
            j = int(rng.integers(len(records)))
            i = int(rng.integers(len(records[j]) - 71))
            used[j][i : i + 72] = True
        for ri, r in enumerate(records):
            starts = np.arange(0, len(r) - 71, 72)
            fresh = np.array([not used[ri][i : i + 72].any() for i in starts])
            independent = fresh.any()
            if independent:
                starts = starts[fresh]
            starts = starts[
                np.linspace(0, len(starts) - 1, min(96, len(starts)), dtype=int)
            ]
            for subset in np.array_split(
                starts, max(1, int(np.ceil(len(starts) / 16)))
            ):
                yield (
                    ("TEP", "HAI")[dom],
                    ri,
                    bool(independent),
                    torch.tensor(
                        r[subset[:, None] + np.arange(72)],
                        device="cuda",
                        dtype=torch.float32,
                    ),
                )


def analysis(arm):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    grad = []
    routing = []
    shape = []
    for seed in SEEDS:
        m, _ = parent(arm, seed)
        for dom, ri, independent, x in normal_panels():
            f, d, v, base, _ = m.components(x)
            if arm == "coherent_full":
                c, lv, level, a, g = old_map(f, m.state_update, m.response_update)
                g = g[..., None].expand_as(a)
                sender_load = f[7]
                scene = f[0]
                terms = f[8]
                ok = f[5].bool()
            else:
                from .increment_model import unpack

                c, lv, level, a, g = unpack(f, m.vector())
                sender_load, scene, terms, ok = f[7], f[0], f[8], f[5].bool()
            innovations = g[..., None] * (
                v - (sender_load * scene[..., None, :]).sum(-1)[..., None]
            )
            b = d + level[..., None]
            r = x[:, 64:].mT - b
            target = r.square().mean(-1)
            individual = (r[..., None, :] - innovations).square().mean(-1)
            best, position = individual.masked_fill(~ok, float("inf")).min(-1)
            useful = best < target
            adequate = ok.any(-1)

            def metric(values, mask):
                return (
                    float(values[mask].mean().detach()) if mask.any() else float("nan")
                )

            routing.append(
                dict(
                    arm=arm,
                    seed=seed,
                    domain=dom,
                    record=ri,
                    n=int(target.numel()),
                    n_valid=int(adequate.sum()),
                    n_helpful=int(useful.sum()),
                    raw_accepted=int(ok.sum()),
                    actually_helpful=int(((individual < target[..., None]) & ok).sum()),
                    useful_best_mass=metric(
                        a.gather(-1, position[..., None])[..., 0], useful
                    ),
                    null_when_helpful=metric(1 - a.sum(-1), useful),
                    null_when_none_helpful=metric(1 - a.sum(-1), ~useful),
                )
            )
            final_error = r - (a[..., None] * innovations).sum(-2)
            physical_q = (final_error[..., None, :] @ base @ final_error[..., None])[
                ..., 0, 0
            ] * (-lv).exp()
            for label, mask in [
                ("lower_peer", a.sum(-1) < 0.5),
                ("higher_peer", a.sum(-1) >= 0.5),
            ]:
                if mask.any():
                    e = final_error[mask].detach()
                    cov = e.T @ e / len(e)
                    shape.append(
                        dict(
                            arm=arm,
                            seed=seed,
                            domain=dom,
                            record=ri,
                            group=label,
                            n=len(e),
                            dc_fraction=float(
                                (e.mean(-1).square() * 8).sum()
                                / e.square().sum().clamp_min(1e-10)
                            ),
                            largest_second_moment_fraction=float(
                                torch.linalg.eigvalsh(cov)[-1]
                                / cov.trace().clamp_min(1e-10)
                            ),
                            energy95=float(physical_q[mask].detach().quantile(0.95)),
                            energy50=float(physical_q[mask].detach().median()),
                        )
                    )
            for tag, inc, logvar, valid, weight, gain in [
                (
                    "own",
                    0,
                    lv * 0,
                    torch.ones_like(lv).bool(),
                    1 - a.sum(-1),
                    0 * g[..., 0],
                ),
                (
                    "mix",
                    (a[..., None] * innovations).sum(-2),
                    lv,
                    torch.ones_like(lv).bool(),
                    a.sum(-1),
                    (a * g).sum(-1),
                ),
                *[
                    (
                        str(l),
                        innovations[..., i, :],
                        3
                        * (
                            (terms[..., i, 0] + g[..., i].square() * terms[..., i, 1])
                            / 3
                        ).tanh(),
                        ok[..., i],
                        a[..., i],
                        g[..., i],
                    )
                    for i, l in enumerate((0, 4, 8, 16))
                ],
            ]:
                e = r - inc
                q = (e[..., None, :] @ base @ e[..., None])[..., 0, 0]
                ld = torch.linalg.slogdet(base).logabsdet
                mean_nll = (q - ld) / 16
                nll = (q * (-logvar).exp() - ld + 8 * logvar) / 16
                if valid.any():

                    def avg(y):
                        return float(y[valid].mean().detach())

                    rows.append(
                        dict(
                            arm=arm,
                            seed=seed,
                            domain=dom,
                            record=ri,
                            disjoint_select=independent,
                            view=tag,
                            n=int(valid.sum()),
                            mse=avg(e.square().mean(-1)),
                            base_mse=avg(r.square().mean(-1)),
                            nll=avg(nll),
                            base_nll=avg(
                                (
                                    (r[..., None, :] @ base @ r[..., None])[..., 0, 0]
                                    - ld
                                )
                                / 16
                            ),
                            mean_only_nll=avg(mean_nll),
                            precision_effect=avg(nll - mean_nll),
                            mse_wins=avg(
                                (e.square().mean(-1) < r.square().mean(-1)).float()
                            ),
                            weight=avg(weight),
                            gain=avg(gain),
                        )
                    )
                if tag == "mix":
                    mods = [("route", m.edge), ("null", m.null), ("gain", m.response)]
                    if arm.startswith("increment_"):
                        mods.extend(
                            [
                                ("increment_risk", m.risk_read),
                                ("innovation_gain", m.innovation_read),
                                ("sender_key", m.sender_key),
                            ]
                        )
                    for name, mod in mods:
                        gs = torch.autograd.grad(
                            nll.mean(),
                            tuple(mod.parameters()),
                            retain_graph=True,
                            allow_unused=True,
                        )
                        grad.append(
                            dict(
                                arm=arm,
                                seed=seed,
                                domain=dom,
                                record=ri,
                                component=name,
                                n=x.shape[0],
                                gradient=sum(
                                    float(z.square().sum()) for z in gs if z is not None
                                )
                                ** 0.5,
                            )
                        )
    pd.DataFrame(routing).to_csv(OUT / (arm + "_selection.csv"), index=False)
    pd.DataFrame(shape).to_csv(OUT / (arm + "_shape.csv"), index=False)
    pd.DataFrame(rows).to_csv(OUT / (arm + "_risk.csv"), index=False)
    pd.DataFrame(grad).to_csv(OUT / (arm + "_grad.csv"), index=False)


if __name__ == "__main__":
    analysis(sys.argv[1])
