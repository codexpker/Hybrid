"""Live protected parent NLL and historical full-prediction-supported source pairs."""

import copy
from pathlib import Path
from functools import lru_cache
import time
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from .protected_eval import parent
from .peer_state import features, predictors
from .peer_state_run import source_flat
from .train import normal_groups, digest, write, ROOT

OUT = Path("results/source_discrimination")
SEED = 2025


class Live(nn.Module):
    def __init__(self, seed=SEED):
        super().__init__()
        frozen, sha = parent("protected", seed, "source")
        self.protected = copy.deepcopy(frozen)
        self.encoder = self.protected.old
        self.mixture = self.protected.noise
        self.flat = nn.Parameter(source_flat("peer", seed, "source").clone())
        self.encoder.requires_grad_(True)
        self.mixture.requires_grad_(True)
        self.identity = sha

    def forward(self, x, details=False):
        # Remove only the historical cache-building decorator, not the real graph.
        f, raw = features.__wrapped__(self.protected, x, True)
        mu, resid, _, s = predictors(f, raw, self.flat, x.new_zeros(10), "peer")
        return (s, mu, resid, raw) if details else s


@lru_cache(2)
def source_records(role):
    return normal_groups("source")[role]


def sample(role, count, rng, length=216):
    out = []
    for recs in source_records(role):
        eligible = [r for r in recs if len(r) >= length]
        cells = [
            (k, a, min(a + 256, len(r) - length + 1))
            for k, r in enumerate(eligible)
            for a in range(0, len(r) - length + 1, 256)
        ]
        rows = []
        for ix in rng.integers(len(cells), size=count):
            k, lo, hi = cells[ix]
            a = int(rng.integers(lo, hi))
            rows.append(eligible[k][a : a + length])
        out.append(torch.tensor(np.stack(rows), device="cuda", dtype=torch.float32))
    return out


@torch.no_grad()
def pairs(net, x, rng, kind, reverse_phase=False):
    # x consists of a disjoint144-point reference and72-point scoring window.
    assert x.size(1) == 216
    z = x[:, -72:].clone()
    n, c, _ = z.mT.shape
    if kind == "generic":
        out = z.clone()
        for b in range(len(x)):
            j = int(rng.integers(c))
            sign = float(rng.choice([-1, 1]))
            sd = (z[b, :64, j].var(correction=0) + 0.01).sqrt()
            out[b, 64:66, j] += sign * sd
        return (
            z,
            out,
            dict(
                n=len(x),
                supported=0,
                energy_error=np.nan,
                preserve_error=np.nan,
                break_energy=np.nan,
            ),
        )
    _, _, _, current = net(z, True)
    ix, g = current[2], current[3]
    valid = torch.ones_like(g, dtype=torch.bool)
    for start in (0, 32, 64):
        xx = x[:, start : start + 72]
        _, _, e, raw = net(xx, True)
        b, center, oldix, oldg, p, ep, D, y = raw
        ff = features.__wrapped__(net.protected, xx)
        offset = predictors(ff, raw, net.flat, xx.new_zeros(10), "peer")[2]
        # Restore the full own forecast, then test THIS current sender and gain
        # on earlier complete forecasts, without centered-regression surrogates.
        oldtx = oldg[..., None] * F.pad(
            (y - b - offset[..., None]).gather(1, oldix[..., None].expand(-1, -1, 8))[
                ..., :4
            ],
            (4, 0),
        )
        own = e + oldtx
        candidate = g[..., None] * F.pad(
            (y - b - offset[..., None]).gather(1, ix[..., None].expand(-1, -1, 8))[
                ..., :4
            ],
            (4, 0),
        )
        full = (own - candidate).square().mean(-1)
        selfrisk = own.square().mean(-1)
        valid &= (full < selfrisk - 1e-5 * (selfrisk + 0.01)) & (g.abs() > 1e-5)
    preserve = z.clone()
    disrupt = z.clone()
    support = 0
    ener = 0.0
    check = 0.0
    broken = 0.0
    for b in range(len(x)):
        ids = valid[b].nonzero().flatten()
        if not len(ids):
            continue
        rc = int(ids[int(rng.integers(len(ids)))])
        sender = int(ix[b, rc])
        amp = (z[b, :64, sender].var(correction=0) + 0.01).sqrt() * float(
            rng.choice([-1, 1])
        )
        delta = torch.zeros_like(z[b, 64:])
        onset = 2 if reverse_phase else 0
        delta[onset : onset + 2, sender] = amp
        # Strict lag4 makes the full current structural propagation triangular.
        delta[4:] = g[b][None] * delta[:4, ix[b]]
        alt = delta.clone()
        # Only the validated receiver response timing changes. Same support and energy.
        response = 4 + onset
        other = 4 if reverse_phase else 6
        alt[response : response + 2, rc] = 0
        alt[other : other + 2, rc] = delta[response : response + 2, rc]
        preserve[b, 64:] += delta
        disrupt[b, 64:] += alt
        innovation = delta - g[b][None] * torch.nn.functional.pad(
            delta[:4, ix[b]], (0, 0, 4, 0)
        )
        check = max(check, innovation[:, rc].abs().max().item())
        violation = alt - g[b][None] * torch.nn.functional.pad(
            alt[:4, ix[b]], (0, 0, 4, 0)
        )
        broken += violation[:, rc].square().sum().item()
        ener = max(ener, abs(delta.square().sum().item() - alt.square().sum().item()))
        support += 1
    return (
        preserve,
        disrupt,
        dict(
            n=len(x),
            supported=support,
            energy_error=ener,
            preserve_error=check,
            break_energy=broken,
        ),
    )


def gradients(model):
    parts = {
        "time_frequency": (
            "encoder.token",
            "encoder.qkv",
            "encoder.order",
            "encoder.coord",
        ),
        "relation": (
            "encoder.scene",
            "encoder.sender_key",
            "encoder.receiver_query",
            "encoder.risk_read",
            "encoder.innovation_read",
            "encoder.edge",
        ),
        "distribution": (
            "encoder.decode",
            "encoder.variance",
            "encoder.relation_variance",
            "mixture",
        ),
        "peer_level": ("flat",),
    }
    return {
        k: sum(
            float(p.grad.detach().square().sum())
            for n, p in model.named_parameters()
            if p.grad is not None and n.startswith(prefix)
        )
        ** 0.5
        for k, prefix in parts.items()
    }


def check():
    OUT.mkdir(parents=True, exist_ok=True)
    model = Live()
    frozen, _ = parent("protected", SEED, "source")
    flat = source_flat("peer", SEED, "source")
    xs = sample("select", 4, np.random.default_rng(721006))
    errors = []
    rows = []
    named = []
    tic = time.monotonic()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    for domain, x in zip(("TEP", "HAI"), xs):
        z = x[:, -72:]
        with torch.no_grad():
            f, raw = features(frozen, z, True)
            ref = predictors(f, raw, flat, z.new_zeros(10), "peer")[-1]
        s, mu, r, raw = model(z, True)
        torch.testing.assert_close(s, ref, rtol=1e-4, atol=2e-4)
        errors.append(float((s.detach() - ref).abs().max()))
        opt.zero_grad()
        s.mean().backward()
        bad = [
            n
            for n, p in model.named_parameters()
            if p.grad is not None and not p.grad.isfinite().all()
        ]
        assert not bad, bad
        rows.append(
            dict(domain=domain, loss=float(s.detach().mean()), **gradients(model))
        )
        named.extend(
            dict(
                domain=domain,
                parameter=n,
                count=p.numel(),
                gradient_norm=float(p.grad.norm()) if p.grad is not None else 0.0,
            )
            for n, p in model.named_parameters()
        )
        for c in range(min(z.size(-1), 3)):
            v = z.clone()
            v[:, 64:, c] += 13
            _, m, _, rr = model(v, True)
            torch.testing.assert_close(m[:, c], mu[:, c], rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(rr[4][:, c], raw[4][:, c], rtol=1e-5, atol=1e-5)
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        rows[-1]["changed"] = sum(
            not torch.equal(p, before[n]) for n, p in model.named_parameters()
        )
        model = Live()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    p, d, a = pairs(model, xs[0], np.random.default_rng(77), "relation")
    assert a["energy_error"] < 1e-3 and a["preserve_error"] < 1e-5
    pd.DataFrame(rows).to_csv(OUT / "gradient_check.csv", index=False)
    pd.DataFrame(named).to_csv(OUT / "gradient_named.csv", index=False)
    write(
        OUT / "check.json",
        dict(
            parent=model.identity,
            maximum_nll_error=max(errors),
            parameters=sum(p.numel() for p in model.parameters()),
            pair=a,
            seconds=time.monotonic() - tic,
            optimizer_names=[n for n, p in model.named_parameters()],
        ),
    )
    print(rows, a, flush=True)


@torch.no_grad()
def prepare():
    path = OUT / "source_pool.pt"
    if path.exists():
        return
    OUT.mkdir(parents=True, exist_ok=True)
    teacher = Live().eval()
    tic = time.monotonic()
    data = {}
    audit = []
    for role, count, seed in (("fit", 4096, 551001), ("select", 128, 552001)):
        raw = sample(role, count, np.random.default_rng(seed))
        data[role] = []
        for domain, windows216 in zip(("TEP", "HAI"), raw):
            item = {"clean": windows216[:, -72:].cpu()}
            for kind in ("relation", "generic"):
                views = [[], []]
                mask = []
                for j in range(0, len(windows216), 64):
                    xx = windows216[j : j + 64]
                    pr, di, a = pairs(
                        teacher, xx, np.random.default_rng(seed + 731 + j), kind
                    )
                    active = (pr - di).square().sum((1, 2)) > 1e-10
                    views[0].append(pr.cpu())
                    views[1].append(di.cpu())
                    mask.append(active.cpu())
                    audit.append(
                        dict(role=role, domain=domain, kind=kind, offset=j, **a)
                    )
                item[kind] = (torch.cat(views[0]), torch.cat(views[1]), torch.cat(mask))
            data[role].append(item)
    clean = torch.cat([teacher(v["clean"][:64].cuda()).cpu() for v in data["fit"]])
    a = max(1e-4, float(1.4826 * (clean - clean.median()).abs().median()))
    data["scale"] = a
    torch.save(data, path)
    pd.DataFrame(audit).to_csv(OUT / "pair_audit.csv", index=False)
    write(
        OUT / "pool.json",
        dict(
            parent=teacher.identity,
            sha=digest(path),
            scale=a,
            seconds=time.monotonic() - tic,
            fit_windows_per_source=4096,
            select_windows_per_source=128,
        ),
    )


def pool():
    d = torch.load(OUT / "source_pool.pt", weights_only=False)
    for role in ("fit", "select"):
        for item in d[role]:
            item["clean"] = item["clean"].cuda()
            for kind in ("relation", "generic"):
                item[kind] = tuple(t.cuda() for t in item[kind])
    return d


def pair_loss(model, item, ids, kind, scale):
    a, b, mask = item[kind]
    ids = torch.as_tensor(ids, device=a.device)
    mask = mask[ids]
    if not mask.any():
        return model.flat.sum() * 0
    pr = model(a[ids][mask])
    di = model(b[ids][mask])
    return scale * F.softplus(1 + (pr - di) / scale).mean()


@torch.no_grad()
def validation(model, data, kind):
    clean = []
    paired = []
    difference = []
    for item in data["select"]:
        clean.append(float(model(item["clean"]).mean()))
        paired.append(
            float(
                pair_loss(
                    model, item, np.arange(len(item["clean"])), kind, data["scale"]
                )
            )
        )
        a, b, mask = item[kind]
        difference.append(float((model(b[mask]) - model(a[mask])).mean()))
    return dict(normal=clean, pair=paired, difference=difference)


def fit(arm):
    dst = OUT / "models" / arm
    dst.mkdir(parents=True, exist_ok=True)
    if (dst / "receipt.json").exists():
        return
    data = pool()
    m = Live()
    initial = validation(m, data, "generic" if arm == "G" else "relation")
    torch.save(m.state_dict(), dst / "initial.pt")
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-4)
    rng = np.random.default_rng(2025 + 33)
    rpair = np.random.default_rng(7811)
    kind = "generic" if arm == "G" else "relation"
    tic = time.monotonic()
    best = float("inf")
    curve = []
    grads = []
    for step in range(961):
        if step % 80 == 0:
            v = validation(m, data, kind)
            objective = np.mean(v["normal"]) + (
                0.1 * np.mean(v["pair"]) if arm != "A" else 0
            )
            eligible = (
                np.mean(v["normal"]) <= np.mean(initial["normal"]) + 0.1 * data["scale"]
            )
            curve.append(
                dict(step=step, **v, objective=objective, eligible=bool(eligible))
            )
            if eligible and objective < best:
                selected = step
                best = objective
                torch.save(m.state_dict(), dst / "selected.pt")
            print(arm, step, v, flush=True)
        if step == 960:
            break
        opt.param_groups[0]["lr"] = 1e-4 * min(1, (step + 1) / 80)
        opt.zero_grad()
        for item in data["fit"]:
            ids = rng.integers(len(item["clean"]), size=16)
            loss = m(item["clean"][ids]).mean() / 2
            if arm != "A":
                pids = rpair.integers(len(item["clean"]), size=4)
                loss = loss + 0.05 * pair_loss(m, item, pids, kind, data["scale"])
            loss.backward()
        if step % 80 == 0:
            grads.append(dict(step=step, **gradients(m)))
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
        opt.step()
    torch.save(m.state_dict(), dst / "final.pt")
    pd.DataFrame(grads).to_csv(dst / "gradients.csv", index=False)
    write(
        dst / "receipt.json",
        dict(
            seed=SEED,
            arm=arm,
            parent=m.identity,
            pool=digest(OUT / "source_pool.pt"),
            selected=selected,
            curve=curve,
            sha=digest(dst / "selected.pt"),
            seconds=time.monotonic() - tic,
            steps=960,
            parameters=sum(p.numel() for p in m.parameters()),
            extra_pairs_per_update=8 if arm != "A" else 0,
        ),
    )


@lru_cache(1)
def raw_replay():
    from .train import batches

    rng = np.random.default_rng(88013)
    banks = [[], []]
    for _ in range(8):
        for j, x in enumerate(batches(normal_groups("source")["fit"], rng, 32)):
            banks[j].append(x)
    return [torch.cat(v) for v in banks]


def chosen(arm):
    m = Live()
    m.load_state_dict(
        torch.load(
            OUT / "models" / arm / "selected.pt", weights_only=True, map_location="cuda"
        )
    )
    return m


class GraphUpdate:
    def __init__(self, m, inputs, scale, retain, pair_weight=0.1):
        self.m = m
        self.inputs = [x.clone() for x in inputs]
        self.scale = scale
        self.retain = retain
        self.pair_weight = pair_weight
        self.rate = torch.tensor(1e-4, device="cuda")
        self.opt = torch.optim.AdamW(
            m.parameters(), lr=self.rate, weight_decay=1e-4, capturable=True
        )
        self.loss = m.flat.new_zeros(())
        self.preclip = m.flat.new_zeros(())
        params = list(m.parameters())

        def step():
            self.opt.zero_grad(set_to_none=True)
            loss = (
                m(self.inputs[0]).mean()
                + 0.5 * m(self.inputs[1]).mean()
                + 0.5 * m(self.inputs[2]).mean()
            )
            if retain:
                loss = loss + (self.pair_weight / 2) * sum(
                    scale
                    * F.softplus(
                        1 + (m(self.inputs[j]) - m(self.inputs[j + 1])) / scale
                    ).mean()
                    for j in (3, 5)
                )
            loss.backward()
            norm = (
                torch.stack(
                    [p.grad.square().sum() for p in params if p.grad is not None]
                )
                .sum()
                .sqrt()
            )
            factor = (1 / (norm + 1e-6)).clamp(max=1)
            for p in params:
                if p.grad is not None:
                    p.grad.mul_(factor)
            self.loss.copy_(loss.detach())
            self.preclip.copy_(norm.detach())
            self.opt.step()

        saved = {n: p.detach().clone() for n, p in m.named_parameters()}
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                step()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            step()
        with torch.no_grad():
            for n, p in m.named_parameters():
                p.copy_(saved[n])
            for st in self.opt.state.values():
                for v in st.values():
                    if isinstance(v, torch.Tensor):
                        v.zero_()

    def update(self, inputs, rate):
        for a, b in zip(self.inputs, inputs):
            a.copy_(b)
        self.rate.fill_(rate)
        self.graph.replay()


def zero_auxiliary_check():
    d = pool()
    sources = raw_replay()
    m = chosen("A")
    other = copy.deepcopy(m)
    values = [d["fit"][0]["clean"][:16], sources[0][:8], sources[1][:8]]
    for item in d["fit"]:
        a, b, mask = item["relation"]
        ids = mask.nonzero().flatten()[:4]
        values.extend([a[ids], b[ids]])
    ordinary = GraphUpdate(m, values[:3], d["scale"], False)
    zero = GraphUpdate(other, values, d["scale"], True, pair_weight=0)
    for _ in range(10):
        ordinary.update(values[:3], 1e-4)
        zero.update(values, 1e-4)
    diff = max(
        (p - q).abs().max().item() for p, q in zip(m.parameters(), other.parameters())
    )
    with torch.no_grad():
        score = (m(values[0]) - other(values[0])).abs().max().item()
    assert diff < 2e-5 and score < 2e-5, (diff, score)
    write(
        OUT / "zero_auxiliary_check.json",
        dict(
            steps=10,
            parameter_error=diff,
            score_error=score,
            reason="zero-loss execution equivalence, no target fitting or variant selection",
        ),
    )


def graph_check():
    data = pool()
    sources = raw_replay()
    m = chosen("A")
    values = [data["fit"][0]["clean"][:16], sources[0][:8], sources[1][:8]]
    for item in data["fit"]:
        a, b, mask = item["relation"]
        ids = mask.nonzero().flatten()[:4]
        values.extend([a[ids], b[ids]])
    eager = copy.deepcopy(m)
    graph = GraphUpdate(m, values, data["scale"], True)
    opt = torch.optim.AdamW(eager.parameters(), lr=1e-4, weight_decay=1e-4)
    for step in range(3):
        opt.zero_grad()
        loss = (
            eager(values[0]).mean()
            + 0.5 * eager(values[1]).mean()
            + 0.5 * eager(values[2]).mean()
        )
        loss = loss + 0.05 * sum(
            data["scale"]
            * F.softplus(
                1 + (eager(values[j]) - eager(values[j + 1])) / data["scale"]
            ).mean()
            for j in (3, 5)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(eager.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        graph.update(values, 1e-4)
    delta = max(
        (p - q).abs().max().item() for p, q in zip(eager.parameters(), m.parameters())
    )
    torch.testing.assert_close(eager(values[0]), m(values[0]), rtol=1e-4, atol=2e-5)
    tic = time.monotonic()
    for _ in range(100):
        graph.update(values, 1e-4)
    torch.cuda.synchronize()
    seconds = time.monotonic() - tic
    write(
        OUT / "graph_check.json",
        dict(
            max_parameter_error=delta,
            seconds_per_retained_update=seconds / 100,
            loss=float(graph.loss),
            preclip=float(graph.preclip),
            peak_bytes=torch.cuda.max_memory_allocated(),
        ),
    )
    print("graph update", delta, seconds / 100, flush=True)


def adapt(task, arm, retain):
    from .target_response_run import windows

    mode = "retain" if retain else "ordinary"
    dst = OUT / "banks" / task / (arm + "_" + mode)
    if (dst / "trained.json").exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / "inputs" / task / "identity.json").read_text())
    assert digest(ROOT / "inputs" / task / "numeric.npy") == cfg["numeric"]
    assert digest(ROOT / "inputs" / task / "plan.npz") == cfg["plan"]
    with np.load(ROOT / "inputs" / task / "plan.npz") as z:
        plan = z["u"].copy()
    assert plan.shape == (2000, 16)
    raw = torch.tensor(np.load(ROOT / "inputs" / task / "numeric.npy"), device="cuda")
    unique, inverse = np.unique(plan - cfg["origin"], return_inverse=True)
    target = windows(raw, unique)
    ids = inverse.reshape(plan.shape)
    del raw
    m = chosen(arm)
    sources = raw_replay()
    data = pool()
    rng = np.random.default_rng(90127)
    draws = np.stack([[rng.integers(len(s), size=8) for s in sources] for _ in plan])
    pair_rng = np.random.default_rng(98131)
    kind = "generic" if arm == "G" else "relation"
    pairids = []
    for item in data["fit"]:
        # Same bases across relation/generic retain controls, supported by frozen teacher.
        valid = item["relation"][2].nonzero().flatten().cpu().numpy()
        pairids.append(pair_rng.choice(valid, size=(2000, 4)))

    def values(step):
        out = [
            target[ids[step]],
            sources[0][draws[step, 0]],
            sources[1][draws[step, 1]],
        ]
        if retain:
            for j, item in enumerate(data["fit"]):
                a, b, _ = item[kind]
                out.extend([a[pairids[j][step]], b[pairids[j][step]]])
        return out

    tic = time.monotonic()
    graph = GraphUpdate(m, values(0), data["scale"], retain)
    trace = []
    for step in range(2000):
        graph.update(values(step), 1e-4 * min(1, (step + 1) / 200))
        if step % 100 == 0 or step == 1999:
            loss = float(graph.loss)
            norm = float(graph.preclip)
            assert np.isfinite(loss) and np.isfinite(norm), (task, step, loss, norm)
            trace.append(dict(step=step + 1, loss=loss, preclip=norm))
            print(task, arm, mode, step + 1, loss, norm, flush=True)
    torch.cuda.synchronize()
    torch.save(m.state_dict(), dst / "final.pt")
    write(
        dst / "trained.json",
        dict(
            task=task,
            arm=arm,
            mode=mode,
            source=digest(OUT / "models" / arm / "selected.pt"),
            plan=cfg["plan"],
            input=cfg["numeric"],
            sha=digest(dst / "final.pt"),
            trace=trace,
            steps=2000,
            seconds=time.monotonic() - tic,
        ),
    )
    del graph, m
    import gc

    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def score_task(task, arm):
    from .target_response_run import windows

    root = OUT / "scores" / task / arm
    if (root / "receipt.json").exists():
        return
    root.mkdir(parents=True, exist_ok=True)
    tic = time.monotonic()
    cfg = json.loads((ROOT / "inputs" / task / "identity.json").read_text())
    data = torch.tensor(np.load(ROOT / "inputs" / task / "numeric.npy"), device="cuda")
    models = {"Z": chosen(arm)}
    for mode in ("ordinary", "retain"):
        m = chosen(arm)
        m.load_state_dict(
            torch.load(
                OUT / "banks" / task / (arm + "_" + mode) / "final.pt",
                weights_only=True,
                map_location="cuda",
            )
        )
        models[mode] = m
    a = min(x[0] for x in cfg["panels"].values())
    b = max(x[1] for x in cfg["panels"].values())
    scores = {}
    for j in range(a, b, 160):
        end = min(j + 160, b)
        x = windows(data, np.arange(j, end) - cfg["origin"])
        for mode, m in models.items():
            s = m(x).cpu().numpy()
            for panel, (lo, hi) in cfg["panels"].items():
                if mode != "Z" and panel != "query":
                    continue
                if max(lo, j) < min(hi, end):
                    scores.setdefault(mode + "_" + panel, []).append(
                        s[max(lo, j) - j : min(hi, end) - j]
                    )
    np.savez_compressed(
        root / "scores.npz", **{k: np.concatenate(v) for k, v in scores.items()}
    )
    write(
        root / "receipt.json",
        dict(
            task=task,
            variant=arm,
            seed=SEED,
            input=cfg,
            parent=models["Z"].identity,
            source=digest(OUT / "models" / arm / "selected.pt"),
            bank=digest(root / "scores.npz"),
            seconds=time.monotonic() - tic,
        ),
    )


@torch.no_grad()
def initial_targets():
    from .target_response_run import windows

    m = Live()
    rows = []
    for inp in sorted((ROOT / "inputs").iterdir()):
        cfg = json.loads((inp / "identity.json").read_text())
        data = torch.tensor(np.load(inp / "numeric.npy"), device="cuda")
        old = Path("results/protected_peer_state/banks") / inp.name / "peer_2025_source"
        with np.load(old / "scores.npz") as bank:
            for panel, (a, b) in cfg["panels"].items():
                ends = np.linspace(a, b - 1, 64, dtype=int)
                s = m(windows(data, ends - cfg["origin"])).cpu().numpy()
                ref = bank["Z_" + panel][ends - a]
                np.testing.assert_allclose(s, ref, rtol=1e-4, atol=2e-4)
                rows.append(
                    dict(
                        task=inp.name,
                        panel=panel,
                        n=len(s),
                        absolute_max=float(np.abs(s - ref).max()),
                        relative_max=float((np.abs(s - ref) / (1 + np.abs(ref))).max()),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "initial_target_equivalence.csv", index=False)


@torch.no_grad()
def phase_diagnostics():
    teacher = Live()
    raw = sample("select", 128, np.random.default_rng(552001))
    cached = held_pool()
    rows = []
    models = {
        arm: Live() if arm == "initial" else chosen(arm)
        for arm in ("initial", "A", "B", "G")
    }
    audit = []
    for domain, xx, item in zip(("TEP", "HAI"), raw, cached):
        for flip in (False, True):
            ps = []
            ds = []
            masks = []
            for j in range(0, len(xx), 64):
                p, d, a = pairs(
                    teacher,
                    xx[j : j + 64],
                    np.random.default_rng(552001 + 731 + j),
                    "relation",
                    reverse_phase=flip,
                )
                ps.append(p)
                ds.append(d)
                masks.append((p - d).square().sum((1, 2)) > 1e-10)
                audit.append(dict(domain=domain, reverse=flip, **a))
            p, d, mask = torch.cat(ps), torch.cat(ds), torch.cat(masks)
            if not flip:
                torch.testing.assert_close(p, item["relation"][0], rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(d, item["relation"][1], rtol=1e-5, atol=1e-5)
            for arm, m in models.items():
                diff = m(d[mask]) - m(p[mask])
                rows.append(
                    dict(
                        domain=domain,
                        arm=arm,
                        reverse=flip,
                        n=int(mask.sum()),
                        difference=float(diff.mean()),
                        paired_win=float((diff > 0).float().mean()),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "phase_diagnostics.csv", index=False)
    pd.DataFrame(audit).to_csv(OUT / "phase_audit.csv", index=False)


def source_diagnostics():
    from sklearn.metrics import roc_auc_score

    data = pool()
    rows = []
    grad = []
    for arm in ("initial", "A", "B", "G"):
        m = Live() if arm == "initial" else chosen(arm)
        params = list(m.parameters())
        for domain, item in zip(("TEP", "HAI"), data["select"]):
            for kind in ("relation", "generic"):
                a, b, mask = item[kind]
                with torch.no_grad():
                    p = m(a[mask])
                    q = m(b[mask])
                    diff = q - p
                    clean, mu, r, _ = m(item["clean"], True)
                    rows.append(
                        dict(
                            arm=arm,
                            domain=domain,
                            role="source_SELECT",
                            kind=kind,
                            n=int(mask.sum()),
                            difference_mean=float(diff.mean()),
                            difference_median=float(diff.median()),
                            paired_win=float((diff > 0).float().mean()),
                            system_auc=roc_auc_score(
                                np.r_[np.zeros(len(p)), np.ones(len(q))],
                                np.r_[p.cpu().numpy(), q.cpu().numpy()],
                            ),
                            normal_nll=float(clean.mean()),
                            prediction_mse=float(r.square().mean()),
                        )
                    )
                nll = m(item["clean"][:16]).mean()
                gn = torch.autograd.grad(nll, params, allow_unused=True)
                pl = 0.1 * pair_loss(m, item, np.arange(16), kind, data["scale"])
                gp = torch.autograd.grad(pl, params, allow_unused=True)
                v = torch.cat(
                    [
                        (g if g is not None else torch.zeros_like(p)).flatten()
                        for p, g in zip(params, gn)
                    ]
                )
                w = torch.cat(
                    [
                        (g if g is not None else torch.zeros_like(p)).flatten()
                        for p, g in zip(params, gp)
                    ]
                )
                grad.append(
                    dict(
                        arm=arm,
                        domain=domain,
                        kind=kind,
                        normal_norm=float(v.norm()),
                        weighted_pair_norm=float(w.norm()),
                        cosine=float(F.cosine_similarity(v, w, dim=0)),
                        ratio=float(w.norm() / v.norm().clamp_min(1e-12)),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "source_diagnostics.csv", index=False)
    pd.DataFrame(grad).to_csv(OUT / "source_loss_gradients.csv", index=False)


SOURCE_MECHANISM_CACHE = {}


@torch.no_grad()
def mechanism(task, arm):
    from .anchored_probe import records
    from .operating_probe import regime
    from .peer_state import SPLITS
    from sklearn.metrics import roc_auc_score
    from .joint_trajectory import LOG2PI

    dst = OUT / "scores" / task / arm
    oldfile = dst / "mechanism.csv"
    existing = pd.read_csv(oldfile) if oldfile.exists() else pd.DataFrame()
    completed = set(existing.bank) if len(existing) else set()
    if completed == {"archived", "resampled", "fresh"}:
        return
    models = {"Z": chosen(arm)}
    for mode in ("ordinary", "retain"):
        m = chosen(arm)
        m.load_state_dict(
            torch.load(
                OUT / "banks" / task / (arm + "_" + mode) / "final.pt",
                weights_only=True,
                map_location="cuda",
            )
        )
        models[mode] = m
    rows = []
    # Source endpoints are repeated for a task only to keep the full paired task panel.
    for bank, start, ps in (
        ("archived", 680001, 721031),
        ("resampled", 848021, 948031),
        ("fresh", 1204064, 1240192),
    ):
        if bank in completed:
            continue
        for lag, noise in [
            (lag_value, n) for lag_value in (4, 8, 16) for n in (0.04, 0.4)
        ] + [(8, 0.1)]:
            platform = noise == 0.1
            if platform:
                plat, rc = regime(ps, 96)
            vals = {}
            for view in (
                ("clean", "propagated", "violation")
                if platform
                else ("clean", "weak", "propagated", "delay")
            ):
                if platform:
                    x = plat[view][:, -72:]
                else:
                    x, ids = records(start, 96, lag, noise, view)
                    rc = ids[:, 4]
                for mode, m in models.items():
                    cache_key = (arm, bank, lag, noise, view)
                    if mode == "Z" and cache_key in SOURCE_MECHANISM_CACHE:
                        vals[mode, "system", view], vals[mode, "local", view] = (
                            SOURCE_MECHANISM_CACHE[cache_key]
                        )
                        continue
                    f, raw = features.__wrapped__(m.protected, x, True)
                    _, r, _, score = predictors(f, raw, m.flat, x.new_zeros(10), "peer")
                    p = raw[4]
                    q = (r[..., None, :] @ p @ r[..., None])[..., 0, 0]
                    z = f.split(SPLITS, -1)
                    tau, ld, prior = z[5], z[6], z[7][:, 0]
                    local = (
                        -(
                            prior[:, None]
                            + (-0.5 * (q[..., None] * tau - ld + 8 * LOG2PI))
                        ).logsumexp(-1)
                        / 8
                    )
                    vals[mode, "system", view] = score.cpu().numpy()
                    vals[mode, "local", view] = (
                        local[torch.arange(len(x), device=x.device), rc].cpu().numpy()
                    )
                    if mode == "Z":
                        SOURCE_MECHANISM_CACHE[cache_key] = (
                            vals[mode, "system", view],
                            vals[mode, "local", view],
                        )
            for pos, neg in (
                (("violation", "propagated"), ("propagated", "clean"))
                if platform
                else (("weak", "clean"), ("delay", "propagated"))
            ):
                for (mode, stat, view), v in vals.items():
                    if view != pos:
                        continue
                    b = vals[mode, stat, neg]
                    rows.append(
                        dict(
                            task=task,
                            arm=arm,
                            mode=mode,
                            bank=bank,
                            lag=lag,
                            noise=noise,
                            stat=stat,
                            contrast=pos + "-" + neg,
                            auc=roc_auc_score(
                                np.r_[np.ones(96), np.zeros(96)], np.r_[v, b]
                            ),
                            difference=float((v - b).mean()),
                        )
                    )
    pd.concat([existing, pd.DataFrame(rows)], ignore_index=True).to_csv(
        dst / "mechanism.csv", index=False
    )


@lru_cache(1)
def held_pool():
    d = torch.load(OUT / "source_pool.pt", weights_only=False)
    selected = d["select"]
    for item in selected:
        item["clean"] = item["clean"].cuda()
        for kind in ("relation", "generic"):
            item[kind] = tuple(t.cuda() for t in item[kind])
    return selected


def replay_witness():
    from .target_response_run import windows

    data = pool()
    sources = raw_replay()
    rows = []
    for arm in ("A", "B", "G"):
        m = chosen(arm)
        kind = "generic" if arm == "G" else "relation"
        v = validation(m, data, kind)
        receipt = json.loads((OUT / "models" / arm / "receipt.json").read_text())
        ref = next(r for r in receipt["curve"] if r["step"] == receipt["selected"])
        error = max(abs(np.asarray(v["normal"]) - ref["normal"]))
        assert error < 2e-5, error
        rows.append(
            dict(
                stage="source_select",
                task="TEP+HAI",
                arm=arm,
                mode="Z",
                loss_error=float(error),
                gradient_error=np.nan,
            )
        )
    for task, arm, retain in (
        ("PSM", "A", False),
        ("PSM", "B", True),
        ("SWAT", "G", True),
        ("machine-2-3", "B", True),
    ):
        cfg = json.loads((ROOT / "inputs" / task / "identity.json").read_text())
        with np.load(ROOT / "inputs" / task / "plan.npz") as f:
            plan = f["u"]
        raw = torch.tensor(
            np.load(ROOT / "inputs" / task / "numeric.npy"), device="cuda"
        )
        vals = [windows(raw, plan[0] - cfg["origin"])]
        rng = np.random.default_rng(90127)
        draws = [rng.integers(len(s), size=8) for s in sources]
        vals.extend(s[ix] for s, ix in zip(sources, draws))
        rp = np.random.default_rng(98131)
        kind = "generic" if arm == "G" else "relation"
        if retain:
            for item in data["fit"]:
                valid = item["relation"][2].nonzero().flatten().cpu().numpy()
                idx = rp.choice(valid, size=(2000, 4))[0]
                a, b, _ = item[kind]
                vals.extend((a[idx], b[idx]))
        m = chosen(arm)
        g = GraphUpdate(m, vals, data["scale"], retain)
        g.update(vals, 1e-4 / 200)
        ref = json.loads(
            (
                OUT
                / "banks"
                / task
                / (arm + ("_retain" if retain else "_ordinary"))
                / "trained.json"
            ).read_text()
        )["trace"][0]
        loss = float(g.loss)
        norm = float(g.preclip)
        np.testing.assert_allclose(
            [loss, norm], [ref["loss"], ref["preclip"]], rtol=1e-4, atol=2e-5
        )
        rows.append(
            dict(
                stage="first_U_step",
                task=task,
                arm=arm,
                mode="retain" if retain else "ordinary",
                loss_error=abs(loss - ref["loss"]),
                gradient_error=abs(norm - ref["preclip"]),
            )
        )
        del g, m
    pd.DataFrame(rows).to_csv(OUT / "replay_witness.csv", index=False)


@torch.no_grad()
def retained_source(task, arm):
    dst = OUT / "scores" / task / arm
    if (dst / "retention.csv").exists():
        return
    models = {"Z": chosen(arm)}
    for mode in ("ordinary", "retain"):
        m = chosen(arm)
        m.load_state_dict(
            torch.load(
                OUT / "banks" / task / (arm + "_" + mode) / "final.pt",
                weights_only=True,
                map_location="cuda",
            )
        )
        models[mode] = m
    rows = []
    for mode, m in models.items():
        for domain, item in zip(("TEP", "HAI"), held_pool()):
            normal = float(m(item["clean"]).mean())
            for kind in ("relation", "generic"):
                a, b, mask = item[kind]
                first = m(a[mask])
                second = m(b[mask])
                diff = second - first
                rows.append(
                    dict(
                        task=task,
                        arm=arm,
                        mode=mode,
                        source=domain,
                        kind=kind,
                        n=int(mask.sum()),
                        normal_nll=normal,
                        difference=float(diff.mean()),
                        win=float((diff > 0).float().mean()),
                    )
                )
    pd.DataFrame(rows).to_csv(dst / "retention.csv", index=False)


def retention_queue(j):
    jobs = [
        (t.name, arm)
        for t in sorted((ROOT / "inputs").iterdir())
        for arm in ("A", "B", "G")
    ]
    for task, arm in jobs[j::4]:
        while not (OUT / "scores" / task / arm / "receipt.json").exists():
            time.sleep(10)
        retained_source(task, arm)


def mechanism_queue(j):
    jobs = [
        (t.name, arm)
        for t in sorted((ROOT / "inputs").iterdir())
        for arm in ("A", "B", "G")
    ]
    for task, arm in jobs[j::4]:
        while not (OUT / "scores" / task / arm / "receipt.json").exists():
            time.sleep(10)
        mechanism(task, arm)


def mechanism_extra(j):
    jobs = [
        (t.name, arm)
        for t in sorted((ROOT / "inputs").iterdir())
        for arm in ("A", "B", "G")
    ]
    for task, arm in jobs[j::4]:
        while not (OUT / "scores" / task / arm / "mechanism.csv").exists():
            time.sleep(10)
        time.sleep(1)
        mechanism(task, arm)


def collect():
    from concurrent.futures import ProcessPoolExecutor
    from .revision_metrics import measure

    with ProcessPoolExecutor(8) as ex:
        while True:
            ps = list((OUT / "scores").glob("*/*/receipt.json"))
            list(
                ex.map(
                    measure, [p for p in ps if not (p.parent / "metrics.csv").exists()]
                )
            )
            print("sealed banks", len(ps), flush=True)
            ms = list((OUT / "scores").glob("*/*/mechanism.csv"))
            rs = list((OUT / "scores").glob("*/*/retention.csv"))
            if (
                len(ps) == 90
                and len(ms) == 90
                and len(rs) == 90
                and all(pd.read_csv(f).bank.nunique() == 3 for f in ms)
            ):
                break
            time.sleep(20)
    pd.concat([pd.read_csv(p.parent / "metrics.csv") for p in ps]).to_csv(
        OUT / "entity.csv", index=False
    )
    pd.concat([pd.read_csv(p) for p in ms]).to_csv(OUT / "mechanism.csv", index=False)
    pd.concat([pd.read_csv(p) for p in rs]).to_csv(
        OUT / "source_retention.csv", index=False
    )
    ids = []
    for p in ps:
        j = json.loads(p.read_text())
        ids.append(
            dict(
                task=j["task"],
                arm=j["variant"],
                seed=j["seed"],
                source=j["source"],
                parent=j["parent"],
                input=j["input"]["numeric"],
                plan=j["input"]["plan"],
                scores=j["bank"],
                seconds=j["seconds"],
            )
        )
    pd.DataFrame(ids).to_csv(OUT / "identities.csv", index=False)
    traces = []
    for p in (OUT / "banks").glob("*/*/trained.json"):
        j = json.loads(p.read_text())
        for row in j["trace"]:
            traces.append(dict(task=j["task"], arm=j["arm"], mode=j["mode"], **row))
    pd.DataFrame(traces).to_csv(OUT / "training_trace.csv", index=False)
    src = []
    for p in (OUT / "models").glob("*/receipt.json"):
        j = json.loads(p.read_text())
        for row in j["curve"]:
            for i, domain in enumerate(("TEP", "HAI")):
                src.append(
                    dict(
                        arm=j["arm"],
                        domain=domain,
                        selected=j["selected"],
                        step=row["step"],
                        normal=row["normal"][i],
                        pair=row["pair"][i],
                        difference=row["difference"][i],
                        eligible=row["eligible"],
                    )
                )
    pd.DataFrame(src).to_csv(OUT / "source_curves.csv", index=False)
    for pattern, name in (
        ("models/*/receipt.json", "source_manifest"),
        ("banks/*/*/trained.json", "adaptation_manifest"),
    ):
        rows = []
        for path in OUT.glob(pattern):
            receipt = json.loads(path.read_text())
            rows.append(
                {k: v for k, v in receipt.items() if k not in ("curve", "trace")}
            )
        pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False)


def queue(j):
    jobs = [
        (t.name, arm)
        for t in sorted((ROOT / "inputs").iterdir())
        for arm in ("A", "B", "G")
    ]
    for task, arm in jobs[j::4]:
        adapt(task, arm, False)
        adapt(task, arm, True)
        score_task(task, arm)
        mechanism(task, arm)
        retained_source(task, arm)


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 1:
        check()
    elif sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "fit":
        fit(sys.argv[2])
    elif sys.argv[1] == "replay-witness":
        replay_witness()
    elif sys.argv[1] == "zero-check":
        zero_auxiliary_check()
    elif sys.argv[1] == "graph":
        graph_check()
    elif sys.argv[1] == "mechanism-extra":
        mechanism_extra(int(sys.argv[2]))
    elif sys.argv[1] == "retention":
        retention_queue(int(sys.argv[2]))
    elif sys.argv[1] == "mechanism":
        mechanism_queue(int(sys.argv[2]))
    elif sys.argv[1] == "initial-targets":
        initial_targets()
    elif sys.argv[1] == "phase-diagnostics":
        phase_diagnostics()
    elif sys.argv[1] == "source-diagnostics":
        source_diagnostics()
    elif sys.argv[1] == "collect":
        collect()
    elif sys.argv[1] == "queue":
        queue(int(sys.argv[2]))
