"""Fixed synthetic tracing and receiver tails on legal normal records, without target labels."""

import json
import time
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from .anchored_probe import records, oracle
from .anchored_model import parent as anchored_parent
from .anchored_validate import holdout
from .anchored_cross import packed, normals
from .relation_scale import OUT, READOUTS, fitted, response, parts
from .revision_tail import reference, groups
from .reference_score import local, pool
from .train import digest, write, batches


@lru_cache(3)
def joint(seed):
    m, sha = anchored_parent("joint", seed)
    receipt = json.loads(
        (
            Path("results/anchored_receiver/banks/PSM")
            / f"joint_{seed}_fresh/receipt.json"
        ).read_text()
    )
    assert receipt["parent"] == sha
    return m, receipt["ref"]


def learned_views(w, seed, with_joint):
    m, fit = fitted("endpoint", seed)
    r, p, v0, vc, ls, z, q = response(m, w, fit)
    for k in READOUTS:
        matrix = (
            p
            if k == "network"
            else torch.eye(8, device=w.device)
            / ({"simple": v0, "conditional": vc}[k][..., None, None])
        )
        yield k, r, matrix, packed(q[k], ls), fit["refs"][k]
    if with_joint:
        am, ref = joint(seed)
        mu, physical, *_ = am.conditional(w)
        r = w[:, 64:].transpose(1, 2) - mu
        q = (r.unsqueeze(-2) @ physical @ r.unsqueeze(-1))[..., 0, 0]
        yield "anchored_joint", r, physical, packed(q, ls), ref


def trace(seed, lag, noise, model, view, z, ref, r, matrix, receivers, offset, raw):
    e = local(z, ref)
    q = z[..., 0]
    ix = np.arange(len(e))
    k = int(np.ceil(np.sqrt(e.shape[1])))

    def ordering(v):
        order = np.argsort(-v, axis=1, kind="stable")
        return order, (order == receivers[:, None]).argmax(1) + 1

    order, rank = ordering(e)
    _, rawrank = ordering(q)
    system = pool(e)
    loc = e[ix, receivers]
    inside = rank <= k
    res = r[ix, receivers].cpu().numpy()
    prec = matrix[ix, receivers].cpu().numpy()
    energy = q[ix, receivers]
    ss = (res**2).sum(1)
    raw["residual"].append(res)
    raw["physical_precision"].append(prec)
    raw["local_all"].append(e)
    raw["energy_all"].append(q)
    rows = dict(
        seed=seed,
        lag=lag,
        noise=noise,
        model=model,
        view=view,
        record=680001 + ix,
        receiver=receivers,
        array_row=offset + ix,
        rms=np.sqrt(ss / 8),
        precision_trace=np.trace(prec, axis1=1, axis2=2) / 8,
        effective_precision=np.divide(
            energy, ss, out=np.full_like(energy, np.nan), where=ss > 0
        ),
        energy=energy,
        local=loc,
        raw_rank=rawrank,
        rank=rank,
        in_top=inside,
        raw_system=pool(np.log1p(q / 8)),
        self_contribution=loc * inside / k,
        other_contribution=system - loc * inside / k,
        system=system,
    )
    return pd.DataFrame(rows)


@torch.no_grad()
def probes():
    blocks = []
    manifests = []
    auc = []
    for seed in (2025, 2026, 2027):
        raw = {
            k: [] for k in ("residual", "physical_precision", "local_all", "energy_all")
        }
        offset = 0
        for lag in (4, 8, 16):
            for noise in (0.04, 0.4):
                wh, ih = records(678900, 192, lag, noise, "clean")
                oracle_ref = reference(oracle(wh, ih, lag, noise, True)[0])
                ds = []
                for view in ("clean", "propagated", "delay", "weak"):
                    w, ids = records(680001, 96, lag, noise, view)
                    for model, r, p, z, ref in learned_views(w, seed, True):
                        ds.append(
                            trace(
                                seed,
                                lag,
                                noise,
                                model,
                                view,
                                z,
                                ref,
                                r,
                                p,
                                ids[:, 4].cpu().numpy(),
                                offset,
                                raw,
                            )
                        )
                        offset += len(w)
                    if seed == 2025:
                        z, r, v = oracle(w, ids, lag, noise, True, receiver_arrays=True)
                        # Return canonical oracle columns to the record's original variable order.
                        inv = ids.argsort(1)
                        ib = np.arange(len(w))[:, None]
                        z = z[ib, inv.cpu().numpy()]
                        g = inv[..., None].expand_as(r)
                        r = r.gather(1, g)
                        v = v.gather(1, g)
                        ds.append(
                            trace(
                                seed,
                                lag,
                                noise,
                                "oracle",
                                view,
                                z,
                                oracle_ref,
                                r,
                                torch.diag_embed(v.reciprocal()),
                                ids[:, 4].cpu().numpy(),
                                offset,
                                raw,
                            )
                        )
                        offset += len(w)
                panel = pd.concat(ds, ignore_index=True)
                panel = panel.join(
                    panel[panel.view == "clean"]
                    .set_index(["model", "record"])[["system", "other_contribution"]]
                    .add_prefix("clean_"),
                    on=["model", "record"],
                )
                panel = panel.join(
                    panel[panel.view == "propagated"]
                    .set_index(["model", "record"])
                    .system.rename("propagated_system"),
                    on=["model", "record"],
                )
                panel["change_vs_clean"] = panel.system - panel.clean_system
                panel["change_vs_propagated"] = panel.system - panel.propagated_system
                for model, d in panel.groupby("model"):
                    for pos, neg in [
                        ("delay", "propagated"),
                        ("delay", "clean"),
                        ("weak", "clean"),
                        ("propagated", "clean"),
                    ]:
                        a = d[d.view == pos]
                        b = d[d.view == neg]
                        for col in ("rms", "energy", "local", "raw_system", "system"):
                            auc.append(
                                dict(
                                    seed=seed,
                                    lag=lag,
                                    noise=noise,
                                    model=model,
                                    contrast=pos + "-" + neg,
                                    readout=col,
                                    records=len(a),
                                    auc=roc_auc_score(
                                        np.repeat([1, 0], len(a)), np.r_[a[col], b[col]]
                                    ),
                                )
                            )
                blocks.append(panel)
        path = OUT / f"controlled_arrays_{seed}.npz"
        np.savez_compressed(path, **{k: np.concatenate(a) for k, a in raw.items()})
        manifests.append(
            dict(seed=seed, file=path.name, rows=offset, sha256=digest(path))
        )
    pd.DataFrame(auc).to_csv(OUT / "probe_auc.csv", index=False)
    pd.concat(blocks, ignore_index=True).to_csv(
        OUT / "trace.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    write(OUT / "trace_assets.json", manifests)


@torch.no_grad()
def normal_panels():
    tails = []
    tops = []
    checks = []
    for seed in (2025, 2026, 2027):
        m, f = fitted("endpoint", seed)
        x = next(batches(groups("source")["select"], np.random.default_rng(88093), 16))
        a = parts(m, x)
        w = x.clone()
        w[:, 64:, 2] += 100
        b = parts(m, w)
        differences = [float((u[:, 2] - v[:, 2]).abs().max()) for u, v in zip(a, b)]
        exact = float((a[0] - m.conditional(x)[0]).abs().max())
        assert max(differences) == exact == 0, (differences, exact)
        checks.append(dict(seed=seed, hidden_changes=differences, old_mean_error=exact))
        panels = list(normals()) + [
            (f"independent-{d}-{j}", x) for d, j, starts, x in holdout()
        ]
        for name, x in panels:
            for model, r, prec, z, ref in learned_views(x, seed, False):
                e = local(z, ref)
                q = z[..., 0]
                n, c = e.shape
                k = int(np.ceil(np.sqrt(c)))
                chosen = np.zeros_like(e, dtype=bool)
                np.put_along_axis(
                    chosen, np.argsort(-e, kind="stable")[:, :k], True, axis=1
                )
                bins = np.searchsorted(ref["cuts"], z[..., 4], side="right")
                var = torch.linalg.inv(prec).diagonal(dim1=-2, dim2=-1).cpu().numpy()
                err = r.cpu().numpy()
                pv = prec.diagonal(dim1=-2, dim2=-1).mean(-1).cpu().numpy()
                for i in range(c):
                    high = chosen[:, i]
                    con = high * e[:, i] / k
                    tops.append(
                        (
                            name,
                            seed,
                            model,
                            i,
                            n,
                            int(high.sum()),
                            con.mean(),
                            *np.quantile(con, [0.5, 0.95, 0.99]),
                        )
                    )
                for j in [-1, 0, 1, 2, 3]:
                    sel = bins == j if j >= 0 else np.ones_like(chosen)
                    if not sel.any():
                        continue
                    for k1, arr in [
                        ("rms", np.sqrt((err**2).mean(-1))),
                        ("precision", pv),
                        ("energy", q),
                        ("local", e),
                        ("variance", var.mean(-1)),
                        ("system", pool(e)),
                    ]:
                        if k1 == "system" and j >= 0:
                            continue
                        vals = arr if k1 == "system" else arr[sel]
                        tails.append(
                            (
                                name,
                                seed,
                                model,
                                j,
                                k1,
                                vals.size,
                                *np.quantile(vals, [0.5, 0.9, 0.95, 0.99]),
                                vals.max(),
                            )
                        )
    pd.DataFrame(
        tails,
        columns="record seed model bin statistic count median p90 p95 p99 maximum".split(),
    ).to_csv(OUT / "normal_tails.csv.gz", index=False)
    pd.DataFrame(
        tops,
        columns="record seed model receiver windows top_count mean_contribution median p95 p99".split(),
    ).to_csv(OUT / "normal_contributions.csv.gz", index=False)
    write(OUT / "checks.json", checks)


if __name__ == "__main__":
    tic = time.monotonic()
    probes()
    normal_panels()
    write(OUT / "diagnostic_cost.json", dict(seconds=time.monotonic() - tic))
