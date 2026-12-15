"""Post-training derivatives on matched snapshots. No evaluation labels."""

import sys
import copy
import time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from .time_balance import (
    JOBS,
    folder,
    checkpoint,
    read,
    ROOT,
    Source,
    ref,
    tr,
    fields,
    masks,
    gradient,
    load,
    Graph,
    write,
    digest,
    pairs,
)
from .guided_real import source_blocks
from .data import gather
from .correspondence_data import batches
from .correspondence_predict import predict


@torch.no_grad()
def normal(d, s, k, src, checkpoint=checkpoint):
    path = checkpoint(d, s, k)
    m, state = load(path)
    row = dict(domain=d, seed=s, stage=k, checkpoint=digest(path))
    for j, tag in enumerate(["TEP", "HAI"]):
        panel = src.panel("select", j)
        loss, mse, patch = tr.E.source_loss(m, src, panel, j)
        row.update(
            {
                tag + "_loss": loss,
                tag + "_mse": mse,
                tag + "_patch": patch,
                tag + "_native": mse + 0.005 * patch,
            }
        )
        out = []
        for clean, _, edit in batches("real", "select", j, 8):
            x = torch.as_tensor(np.concatenate([clean, edit]), device="cuda").flatten(
                0, 1
            )
            out.append(predict(m, x)[:, 0].reshape(2, -1).cpu().numpy())
        a, b = np.concatenate(out, axis=1)
        row[tag + "_proxy_auc"] = float(
            roc_auc_score(np.r_[np.zeros_like(a), np.ones_like(b)], np.r_[a, b])
        )
        row[tag + "_gap"] = float((b - a).mean())
    x, ends = list(source_blocks())[-1]
    scores = (
        torch.cat(
            [
                predict(m, gather(x, ends[i : i + 16]))[:, 0]
                for i in range(0, len(ends), 16)
            ]
        )
        .cpu()
        .numpy()
    )
    assert len(scores) == 510
    row["cut"] = float(np.sort(scores)[485])
    row["loss"] = (row["TEP_loss"] + row["HAI_loss"]) * 0.5
    row["native"] = (row["TEP_native"] + row["HAI_native"]) * 0.5
    row["proxy_auc"] = (row["TEP_proxy_auc"] + row["HAI_proxy_auc"]) * 0.5
    row["step"] = state["step"]
    return row


def gchan(m, x, h, one):
    v = fields(m, x, h)
    g, _ = gradient(m, (v * one).sum())
    return g, v.detach()


def adam(m, state, params, g):
    inst = copy.deepcopy(m)
    opt = tr.optimizer(inst)
    if state is not None:
        opt.load_state_dict(copy.deepcopy(state))
    keys = {n for n, p in m.named_parameters() if id(p) in {id(a) for a in params}}
    ps = [p for n, p in inst.named_parameters() if n in keys]
    for p, v in zip(ps, g.split([p.numel() for p in ps])):
        p.grad = v.view_as(p).clone()  # clip must not mutate diagnostic inputs
    torch.nn.utils.clip_grad_norm_(inst.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return inst, tr.vectors(inst) - tr.vectors(m)


def probe(
    d, s, k, pool, src, windows, channels, steps, *, checkpoint=checkpoint, weights=None
):
    m, _ = load(checkpoint(d, s, "Z"))
    fit = read(ROOT / f"fit{s}.json")
    config = read(ref.old(s) / "real/fixed.json")
    scale = fit["source"] if k in ("U2", "U3") else 1.0
    balance = k in ("U1", "U3")
    arch = checkpoint(d, s, k)
    plan, _ = src.schedule(s, "adapt", 2000, 8)
    stream = tr.pools("real", 2)
    last = -1
    graph = None
    for i in (0, 100, 1000, 1995):
        path = arch.with_name(f"step{i}.pt") if i else checkpoint(d, s, "Z")
        z = torch.load(path, map_location="cpu", weights_only=False)
        if i:
            assert z["step"] == i
        m.load_state_dict(z["model"])
        key = dict(domain=d, seed=s, stage=k, step=i + 1)
        for _ in range(last + 1, i):
            [next(it) for it in stream]
        block = pairs(stream)
        last = i
        m.zero_grad(set_to_none=True)
        tr.native(m, (src, plan), None, i, s)
        tr.aux_grad(m, block, i % 5, config["scale"], config["weight"]["Generic"])
        torch.manual_seed(s * 1000000 + i * 10)
        x = pool.get(pool.plan["u"][i])
        h = masks(m, x)
        orig, params = gradient(m, m(x[:4], h[:4])["loss"])
        gs = torch.cat([p.grad.flatten() for p in params]) * scale
        c = x.shape[-1]
        one = torch.eye(c, device="cuda")
        if graph is None:
            graph = Graph(lambda a, b, e: gchan(m, a, b, e), x[:1], h[:1], one[0])
        hist = []
        for j in range(16):
            a = x[j : j + 1]
            b = h[j : j + 1]
            if j == 0 or (i == 0 and j in (1, 2, 3)):
                g0, _ = gradient(m, m(a, b)["loss"])
            res = [graph(a, b, f) for f in one]
            grads = torch.stack([r[0] for r in res])
            v = res[0][1].flatten()
            raw = grads.mean(0)
            if j == 0 or (i == 0 and j in (1, 2, 3)):
                assert (raw - g0).norm() < 2e-4 * g0.norm() + 1e-6
            w = (
                (fit["cap"] / v.clamp_min(1e-12)).clamp_max(1.0)
                if balance
                else torch.ones_like(v)
            )
            if weights is not None:
                assert k == "U4" and not balance
                w = w * weights[i, j]
            partial = (grads * w[:, None]).mean(0)
            cap = (
                (fit["bound"] / partial.norm().clamp_min(1e-12)).clamp_max(1.0)
                if balance
                else v.new_tensor(1.0)
            )
            hist.append((grads, raw, partial * cap, w, cap, v))
        gt = torch.stack([r[2] for r in hist]).mean(0)
        full = gs + gt
        clip = (1.0 / (full.norm() + 1e-6)).clamp_max(1.0)
        denom = full.square().sum()
        for j, (grads, raw, eff, w, cap, v) in enumerate(hist):
            task = pool.names[pool.ids[i, j]]
            unit = dict(**key, slot=j, task=task, end=int(pool.ends[i, j]))
            gn = grads.norm(dim=1)
            blockdata = (
                torch.stack(
                    [
                        v,
                        w,
                        gn,
                        gn * w * cap / (16 * c),
                        gn * w * cap * clip / (16 * c),
                        grads @ full * w * cap / (16 * c * denom),
                    ],
                    1,
                )
                .cpu()
                .numpy()
            )
            for ix, (loss, weight, rawnorm, pre, post, proj) in enumerate(blockdata):
                channels.append(
                    dict(
                        **unit,
                        channel=ix,
                        loss=loss,
                        weight=weight,
                        raw=rawnorm,
                        pre=pre,
                        post=post,
                        projection=proj,
                    )
                )
            windows.append(
                dict(
                    **unit,
                    energy=float(x[j].square().mean()),
                    raw=float(raw.norm()),
                    loss=float(v.mean()),
                    cap=float(cap),
                    pre=float(eff.norm() / 16),
                    post=float(eff.norm() * clip / 16),
                    projection=float(eff @ full / (16 * denom)),
                    channel_fraction=float((w < 1).float().mean()),
                )
            )
        optstate = z["optimizer"] if i else None
        preserve = full.clone()
        _, du = adam(m, optstate, params, full)
        _, ds = adam(m, optstate, params, gs)
        assert torch.equal(full, preserve) and torch.equal(full, gt + gs)
        steps.append(
            dict(
                **key,
                model=digest(path),
                target=float(gt.norm()),
                source=float(gs.norm()),
                grad=float(full.norm()),
                clip=float(clip),
                cos=float(torch.cosine_similarity(gt, gs, 0)),
                projection=float(gt @ full / denom),
                step_norm=float(du.norm()),
                source_only_step=float(ds.norm()),
                target_displacement=float((du - ds).norm()),
                relative=float((du - ds).norm() / du.norm()),
            )
        )
        if i == 0:
            old = read(ref.paths(d, s) / "verified.json")
            assert old["parent"] == digest(path)
            if not balance and weights is None:
                m.zero_grad(set_to_none=True)
                tr.native(m, (src, plan), pool, i, s)
                tr.aux_grad(m, block, 0, config["scale"], config["weight"]["Generic"])
                gg = torch.cat([p.grad.flatten() for p in params])
                assert (gg - gt - gs / scale).norm() < 2e-4 * gg.norm()
        print(k, i, steps[-1], flush=True)


def energy_grid(d, s, k, pool, *, checkpoint=checkpoint, weights=None):
    # Counterfactual window contributions at the same frozen trajectory age.
    path = checkpoint(d, s, k).with_name("step1000.pt")
    m, _ = load(path)
    fit = read(ROOT / f"fit{s}.json")
    for j, t in enumerate(pool.names):
        rows, slots = np.where(pool.ids == j)
        ends = pool.ends[rows, slots] - pool.details[t]["origin"]
        x = pool.records[j]
        sums = np.r_[0.0, np.square(x.astype(float)).mean(1).cumsum()]
        energies = (sums[ends + 1] - sums[ends - 191]) / 192.0
        order = np.argsort(energies, kind="stable")
        for pct in [50, 95, 100]:
            ix = order[int(np.ceil(len(rows) * pct / 100)) - 1]
            i = int(rows[ix])
            slot = int(slots[ix])
            torch.manual_seed(s * 1000000 + i * 10)
            b = pool.get(pool.plan["u"][i])
            h = masks(m, b)
            v = fields(m, b[slot : slot + 1], h[slot : slot + 1])
            raw, _ = gradient(m, v.mean(), weights is None)
            if weights is not None:
                assert k == "U4"
                reduced = raw * weights[i, slot]
                cap = float(reduced.norm())
            else:
                w = (fit["cap"] / v.detach().clamp_min(1e-12)).clamp_max(1.0)
                reduced, _ = gradient(m, (v * w).mean())
                cap = min(float(reduced.norm()), fit["bound"])
            yield dict(
                domain=d,
                seed=s,
                stage=k,
                task=t,
                percentile=pct,
                source_step=i + 1,
                slot=slot,
                end=int(pool.ends[i, slot]),
                energy=energies[ix],
                raw=float(raw.norm()),
                after_channels=float(reduced.norm()),
                bounded=cap,
                effective=cap if k in ("U1", "U3", "U4") else float(raw.norm()),
            )


def run(d, s, k):
    start = time.monotonic()
    tr.E.configure(44000 + s)
    src = Source()
    dest = folder(d, s, k)
    domains = [k] + (["U0", "Z", "S"] if k == "U1" else [])
    validation = [normal(d, s, a, src) for a in domains]
    pool = ref.Pool(d)
    windows = []
    channels = []
    steps = []
    for a in domains:
        if a.startswith("U"):
            probe(d, s, a, pool, src, windows, channels, steps)
    for name, items in dict(
        validation=validation,
        windows=windows,
        channels=channels,
        steps=steps,
        energy=[
            row
            for a in domains
            if a.startswith("U")
            for row in energy_grid(d, s, a, pool)
        ],
    ).items():
        df = pd.DataFrame(items)
        assert np.isfinite(df.select_dtypes("number")).all().all()
        df.to_csv(dest / (name + ".csv"), index=False)
    assert set(pool.names) == set(w["task"] for w in windows)
    write(
        dest / "probe.json",
        dict(
            seconds=time.monotonic() - start,
            snapshot_version=2,
            windows=len(windows),
            channels=len(channels),
        ),
    )


if __name__ == "__main__":
    run(*JOBS[int(sys.argv[1])])
