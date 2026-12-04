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
    def __init__(self, m, inputs, scale, retain, pair_weight=0.1, *, source_only=False):
        self.m = m
        self.inputs = [x.clone() for x in inputs]
        self.scale = scale
        self.retain = retain
        self.pair_weight = pair_weight
        self.source_only = source_only
        assert len(inputs) == (6 if source_only else 7 if retain else 3)
        assert not source_only or retain
        self.rate = torch.tensor(1e-4, device="cuda")
        self.opt = torch.optim.AdamW(
            m.parameters(), lr=self.rate, weight_decay=1e-4, capturable=True
        )
        self.loss = m.flat.new_zeros(())
        self.preclip = m.flat.new_zeros(())
        self.target_loss = m.flat.new_zeros(())
        self.source_loss = m.flat.new_zeros(())
        self.pair_loss = m.flat.new_zeros(())
        params = list(m.parameters())

        def step():
            self.opt.zero_grad(set_to_none=True)
            if source_only:
                target = self.target_loss.new_zeros(())
                source1, source2 = m(self.inputs[0]).mean(), m(self.inputs[1]).mean()
                loss = 0.5 * source1 + 0.5 * source2
            else:
                target = m(self.inputs[0]).mean()
                source1, source2 = m(self.inputs[1]).mean(), m(self.inputs[2]).mean()
                loss = target + 0.5 * source1 + 0.5 * source2
            pair = self.pair_loss.new_zeros(())
            if retain:
                pair = 0.5 * sum(
                    scale
                    * F.softplus(
                        1 + (m(self.inputs[j]) - m(self.inputs[j + 1])) / scale
                    ).mean()
                    for j in ((2, 4) if source_only else (3, 5))
                )
                loss = loss + self.pair_weight * pair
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
            self.target_loss.copy_(target.detach())
            self.source_loss.copy_((0.5 * source1 + 0.5 * source2).detach())
            self.pair_loss.copy_(pair.detach())
            self.opt.step()

        saved = {n: p.detach().clone() for n, p in m.state_dict().items()}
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
            m.load_state_dict(saved)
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


# Supplement: an explicitly calibrated learning dose, with no target evaluation.
DOSE = OUT / "dose"


def dose_group(name):
    if name.startswith(
        ("encoder.order", "encoder.token", "encoder.qkv", "encoder.coord")
    ):
        return "time_frequency"
    if name.startswith(
        (
            "encoder.receiver_query",
            "encoder.sender_key",
            "encoder.risk_read",
            "encoder.innovation_read",
            "encoder.edge",
            "encoder.null",
            "encoder.peer_context",
            "encoder.scene_query",
            "encoder.scene_key",
        )
    ):
        return "relation_read"
    if name.startswith(("encoder.variance", "encoder.relation_variance", "mixture")):
        return "precision_mixture"
    if name.startswith(
        (
            "flat",
            "encoder.decode",
            "encoder.response",
            "encoder.own",
            "encoder.state_update",
            "encoder.response_update",
        )
    ):
        return "mean_response"
    return "normal_state"


def dose_flat(model, grads):
    return torch.cat(
        [
            (torch.zeros_like(p) if g is None else g).flatten()
            for p, g in zip(model.parameters(), grads)
        ]
    )


def dose_batch(data, normal_rng, pair_rng):
    return [
        {
            "normal": normal_rng.integers(len(item["clean"]), size=16).tolist(),
            "pair": pair_rng.integers(len(item["clean"]), size=4).tolist(),
        }
        for item in data["fit"]
    ]


def dose_losses(model, data, batch):
    normal = sum(
        model(item["clean"][ix["normal"]]).mean() / 2
        for item, ix in zip(data["fit"], batch)
    )
    pair = sum(
        pair_loss(model, item, ix["pair"], "relation", data["scale"]) / 2
        for item, ix in zip(data["fit"], batch)
    )
    return normal, pair


def dose_calibrate():
    path = DOSE / "calibration.json"
    if path.exists():
        return
    DOSE.mkdir(parents=True, exist_ok=True)
    data, m = pool(), Live()
    params = list(m.parameters())
    rng = np.random.default_rng(724901)
    ratios, rows, batches = [], [], []
    tic = time.monotonic()
    groups = {
        g: [i for i, (n, _) in enumerate(m.named_parameters()) if dose_group(n) == g]
        for g in {dose_group(n) for n, _ in m.named_parameters()}
    }
    for k in range(8):
        batch = dose_batch(data, rng, rng)
        batches.append(batch)
        normal, pair = dose_losses(m, data, batch)
        gn = torch.autograd.grad(normal, params, allow_unused=True)
        gp = torch.autograd.grad(pair, params, allow_unused=True)
        for group, ids in {"all": list(range(len(params))), **groups}.items():
            n = torch.cat(
                [
                    (torch.zeros_like(params[i]) if gn[i] is None else gn[i]).flatten()
                    for i in ids
                ]
            )
            p = torch.cat(
                [
                    (torch.zeros_like(params[i]) if gp[i] is None else gp[i]).flatten()
                    for i in ids
                ]
            )
            ratio = float(n.norm() / (p.norm() + 1e-12))
            rows.append(
                dict(
                    batch=k,
                    group=group,
                    normal_norm=float(n.norm()),
                    pair_norm=float(p.norm()),
                    cosine=float(F.cosine_similarity(n, p, dim=0)),
                    ratio=ratio,
                )
            )
            if group == "all":
                ratios.append(ratio)
    coefficient = float(np.median(ratios))
    assert np.isfinite(coefficient) and coefficient > 0
    table = pd.DataFrame(rows)
    table["lambda_star"] = coefficient
    table["effective_pair_normal_ratio"] = (
        table.pair_norm * coefficient / table.normal_norm.clip(lower=1e-12)
    )
    table.to_csv(DOSE / "calibration_gradients.csv", index=False)
    write(
        path,
        dict(
            seed=SEED,
            batches=batches,
            rng=724901,
            epsilon=1e-12,
            lambda_star=coefficient,
            ratios=ratios,
            scale=data["scale"],
            parent=m.identity,
            pool=digest(OUT / "source_pool.pt"),
            parameter_groups={n: dose_group(n) for n, _ in m.named_parameters()},
            seconds=time.monotonic() - tic,
        ),
    )
    print("frozen lambda", coefficient, flush=True)


def dose_fit(arm):
    assert arm in ("P", "C")
    cfg = json.loads((DOSE / "calibration.json").read_text())
    dst = DOSE / "models" / arm
    if (dst / "receipt.json").exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    data, m = pool(), Live()
    initial = validation(m, data, "relation")
    torch.save(m.state_dict(), dst / "initial.pt")
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-4)
    rng, rp = np.random.default_rng(2058), np.random.default_rng(7811)
    best, selected = float("inf"), 0
    curve, trace = [], []
    attempted, effective = 0, 0
    tic = time.monotonic()
    for step in range(961):
        if step % 80 == 0:
            v = validation(m, data, "relation")
            objective = (
                float(np.mean(v["pair"]))
                if arm == "P"
                else float(
                    np.mean(v["normal"]) + cfg["lambda_star"] * np.mean(v["pair"])
                )
            )
            excess = np.asarray(v["normal"]) - np.asarray(initial["normal"])
            eligible = bool(np.mean(excess) <= 0.1 * data["scale"])
            curve.append(
                dict(
                    step=step,
                    **v,
                    objective=objective,
                    eligible=eligible,
                    normal_excess=excess.tolist(),
                    per_source_qualified=(excess <= 0.1 * data["scale"]).tolist(),
                )
            )
            if (arm == "P" or eligible) and objective < best:
                best, selected = objective, step
                torch.save(m.state_dict(), dst / "selected.pt")
            if step in (0, 880, 960):
                torch.save(m.state_dict(), dst / f"step{step}.pt")
            print(arm, step, v, "eligible", eligible, flush=True)
        if step == 960:
            break
        batch = dose_batch(data, rng, rp)
        lr = 1e-4 * min(1, (step + 1) / 80)
        opt.param_groups[0]["lr"] = lr
        if step in (0, 80, 480, 880):
            torch.save(
                dict(
                    model=m.state_dict(),
                    optimizer=opt.state_dict(),
                    batch=batch,
                    attempt=step + 1,
                    arm=arm,
                ),
                dst / f"before{step + 1}.pt",
            )
        opt.zero_grad()
        # Match the old B per-source backward accumulation and raw index streams.
        values = []
        for item, ix in zip(data["fit"], batch):
            pl = pair_loss(m, item, ix["pair"], "relation", data["scale"])
            if arm == "P":
                loss = pl / 2
                normal_value = np.nan
            else:
                nl = m(item["clean"][ix["normal"]]).mean()
                loss = (nl + cfg["lambda_star"] * pl) / 2
                normal_value = float(nl.detach())
            loss.backward()
            values.append((normal_value, float(pl.detach())))
            ids = torch.tensor(ix["pair"], device="cuda")
            attempted += len(ids)
            effective += int(item["relation"][2][ids].sum())
        norm = torch.nn.utils.clip_grad_norm_(
            m.parameters(), 1, error_if_nonfinite=True
        )
        opt.step()
        if step % 80 == 0:
            trace.append(
                dict(
                    step=step + 1,
                    lr=lr,
                    unclipped_norm=float(norm),
                    TEP_normal=values[0][0],
                    HAI_normal=values[1][0],
                    TEP_pair=values[0][1],
                    HAI_pair=values[1][1],
                )
            )
    torch.save(m.state_dict(), dst / "final.pt")
    pd.DataFrame(trace).to_csv(dst / "trace.csv", index=False)
    write(
        dst / "receipt.json",
        dict(
            arm=arm,
            seed=SEED,
            selected=selected,
            curve=curve,
            steps=960,
            parent=m.identity,
            pool=digest(OUT / "source_pool.pt"),
            lambda_star=cfg["lambda_star"],
            normal_gradient=arm == "C",
            attempted_pairs=attempted,
            effective_pairs=effective,
            selected_sha=digest(dst / "selected.pt"),
            final_sha=digest(dst / "final.pt"),
            seconds=time.monotonic() - tic,
        ),
    )


def dose_states():
    states = [("initial", None)]
    states += [
        (f"{a}_{s}", OUT / "models" / a / ("selected.pt" if s == 880 else "final.pt"))
        for a in ("A", "B", "G")
        for s in (880, 960)
    ]
    for a in ("P", "C"):
        dst = DOSE / "models" / a
        states += [(f"{a}_{s}", dst / f"step{s}.pt") for s in (880, 960)]
        states.append((f"{a}_selected", dst / "selected.pt"))
    return states


def dose_model(path):
    m = Live().eval()
    if path is not None:
        m.load_state_dict(torch.load(path, weights_only=True, map_location="cuda"))
    return m


@torch.no_grad()
def dose_simple_panel(m, data):
    v = validation(m, data, "relation")
    return {
        domain: dict(
            normal=v["normal"][i], difference=v["difference"][i], pair=v["pair"][i]
        )
        for i, domain in enumerate(("TEP", "HAI"))
    }


def dose_interventions(arm):
    data = pool()
    cfg = json.loads((DOSE / "calibration.json").read_text())
    rows, panel_rows = [], []
    tic = time.monotonic()
    for attempt in (1, 81, 481, 881):
        state = torch.load(
            DOSE / "models" / arm / f"before{attempt}.pt",
            weights_only=False,
            map_location="cuda",
        )
        base = dose_model(None)
        base.load_state_dict(state["model"])
        before = {n: p.detach().clone() for n, p in base.named_parameters()}
        panel0 = dose_simple_panel(base, data)
        gn, gp = dose_losses(base, data, state["batch"])
        params = list(base.parameters())
        ng = torch.autograd.grad(gn, params, allow_unused=True)
        pg = torch.autograd.grad(gp, params, allow_unused=True)
        displacements = {}
        for label, coefficient in (
            ("normal", 0.0),
            ("old_dose", 0.1),
            ("calibrated", cfg["lambda_star"]),
        ):
            m = dose_model(None)
            m.load_state_dict(state["model"])
            opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-4)
            opt.load_state_dict(copy.deepcopy(state["optimizer"]))
            opt.zero_grad()
            normal, pair = dose_losses(m, data, state["batch"])
            (normal if coefficient == 0 else normal + coefficient * pair).backward()
            preclip = float(
                torch.nn.utils.clip_grad_norm_(
                    m.parameters(), 1, error_if_nonfinite=True
                )
            )
            opt.step()
            delta = {n: p.detach() - before[n] for n, p in m.named_parameters()}
            displacements[label] = delta
            panel = dose_simple_panel(m, data)
            for domain in panel:
                panel_rows.append(
                    dict(
                        arm=arm,
                        attempt=attempt,
                        update=label,
                        coefficient=coefficient,
                        domain=domain,
                        unclipped_norm=preclip,
                        **{k + "_before": v for k, v in panel0[domain].items()},
                        **{k + "_after": v for k, v in panel[domain].items()},
                    )
                )
        groups = sorted({dose_group(n) for n in before})
        for label, coefficient in (
            ("old_dose", 0.1),
            ("calibrated", cfg["lambda_star"]),
        ):
            for group in ["all"] + groups:
                ids = [
                    i
                    for i, (n, _) in enumerate(base.named_parameters())
                    if group == "all" or dose_group(n) == group
                ]
                nvec = torch.cat(
                    [
                        (
                            torch.zeros_like(params[i]) if ng[i] is None else ng[i]
                        ).flatten()
                        for i in ids
                    ]
                )
                pvec = torch.cat(
                    [
                        (
                            torch.zeros_like(params[i]) if pg[i] is None else pg[i]
                        ).flatten()
                        for i in ids
                    ]
                )
                names = [
                    n for i, (n, _) in enumerate(base.named_parameters()) if i in ids
                ]
                u = torch.cat([displacements["normal"][n].flatten() for n in names])
                v = torch.cat([displacements[label][n].flatten() for n in names])
                rows.append(
                    dict(
                        arm=arm,
                        attempt=attempt,
                        update=label,
                        group=group,
                        coefficient=coefficient,
                        normal_gradient_norm=float(nvec.norm()),
                        pair_gradient_norm=float(pvec.norm()),
                        gradient_cosine=float(F.cosine_similarity(nvec, pvec, dim=0)),
                        normal_displacement=float(u.norm()),
                        joint_displacement=float(v.norm()),
                        displacement_difference=float((v - u).norm()),
                        relative_update_difference=float(
                            (v - u).norm() / u.norm().clamp_min(1e-12)
                        ),
                        update_cosine=float(F.cosine_similarity(u, v, dim=0)),
                    )
                )
        # All clones are discarded; the recorded official state remains immutable.
    pd.DataFrame(rows).to_csv(DOSE / f"interventions_{arm}.csv", index=False)
    pd.DataFrame(panel_rows).to_csv(
        DOSE / f"intervention_panels_{arm}.csv", index=False
    )
    write(
        DOSE / f"intervention_receipt_{arm}.json",
        dict(seconds=time.monotonic() - tic, attempts=[1, 81, 481, 881]),
    )


@torch.no_grad()
def dose_measure(m, x, rc=None):
    from .peer_state import SPLITS
    from .joint_trajectory import LOG2PI

    f, raw = features.__wrapped__(m.protected, x, True)
    _, r, _, score = predictors(f, raw, m.flat, x.new_zeros(10), "peer")
    p = raw[4]
    z = f.split(SPLITS, -1)
    tau, ld, lp = z[5], z[6], z[7][:, 0]
    q = (r[..., None, :] @ p @ r[..., None])[..., 0, 0]
    logjoint = lp - 0.5 * (q[..., None] * tau - ld + 8 * LOG2PI).sum(1)
    torch.testing.assert_close(
        -logjoint.logsumexp(-1) / (8 * x.size(-1)), score, rtol=1e-4, atol=2e-4
    )
    posterior = logjoint.softmax(-1)
    inv_diag = torch.linalg.inv(p.double()).diagonal(dim1=-2, dim2=-1).mean(-1)
    # Innovation covariance, not an asserted full conditional prediction variance.
    variance = inv_diag * (lp.softmax(-1)[:, None] / tau).sum(-1)
    precision = (ld / 8).exp().mul(lp.softmax(-1)[:, None]).sum(-1)
    energy = (q[..., None] * tau * posterior[:, None]).sum(-1) / 8
    vals = dict(
        score=score,
        mse=r.square().mean((1, 2)),
        level_mse=r.mean(-1).square().mean(1),
        shape_mse=r.var(-1, correction=0).mean(1),
        innovation_variance=variance.mean(1),
        geometric_precision=precision.mean(1),
        largest_precision=precision.max(1).values,
        posterior_energy=energy.mean(1),
    )
    if rc is not None:
        from .peer_state_probe import scores

        n = torch.arange(len(x), device=x.device)
        local = (
            -(lp[:, None] - 0.5 * (q[..., None] * tau - ld + 8 * LOG2PI)).logsumexp(-1)
            / 8
        )
        cond = scores(f, raw, rc, m.flat, x.new_zeros(10 + m.flat.numel()), "peer")[
            :, 0
        ]
        vals.update(
            local_innovation_nll=local[n, rc],
            local_conditional_nll=cond,
            local_mse=r[n, rc].square().mean(-1),
            local_residual_mean=r[n, rc].mean(-1),
            local_variance=variance[n, rc],
            local_energy=energy[n, rc],
        )
    return {k: v.cpu().numpy() for k, v in vals.items()}


def dose_quantiles(x):
    x = np.asarray(x)
    assert len(x) and np.isfinite(x).all()
    return dict(
        mean=float(x.mean()),
        median=float(np.median(x)),
        q01=float(np.quantile(x, 0.01)),
        q05=float(np.quantile(x, 0.05)),
        q25=float(np.quantile(x, 0.25)),
        q75=float(np.quantile(x, 0.75)),
        q95=float(np.quantile(x, 0.95)),
        q99=float(np.quantile(x, 0.99)),
        minimum=float(x.min()),
        maximum=float(x.max()),
    )


@torch.no_grad()
def dose_source_eval(name):
    from sklearn.metrics import roc_auc_score

    paths = dict(dose_states())
    dst = DOSE / "evaluation" / name
    if (dst / "source_receipt.json").exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    path = paths[name]
    m = dose_model(path)
    data = pool()
    rows = []
    banks = {}
    tic = time.monotonic()
    for role in ("fit", "select"):
        for domain, item in zip(("TEP", "HAI"), data[role]):
            # Entire original raw source pools. No extra sampling or teacher fitting.
            normal = {}
            for j in range(0, len(item["clean"]), 64):
                out = dose_measure(m, item["clean"][j : j + 64])
                for k, v in out.items():
                    normal.setdefault(k, []).append(v)
            normal = {k: np.concatenate(v) for k, v in normal.items()}
            pr, di, mask = item["relation"]
            ids = mask.nonzero().flatten()
            output = [{}, {}]
            for j in range(0, len(ids), 64):
                ix = ids[j : j + 64]
                # Edit identity is recovered only for explanatory local diagnostics.
                rc = (di[ix] - pr[ix]).square().sum(1).argmax(-1)
                for result, xx in zip(output, (pr[ix], di[ix])):
                    for k, v in dose_measure(m, xx, rc).items():
                        result.setdefault(k, []).append(v)
            output = [{k: np.concatenate(v) for k, v in o.items()} for o in output]
            a, b = output
            difference = b["score"] - a["score"]
            pair = float(
                np.mean(data["scale"] * np.logaddexp(0, 1 - difference / data["scale"]))
            )
            row = dict(
                state=name,
                role=role,
                domain=domain,
                normal_n=len(normal["score"]),
                pair_n=len(ids),
                pair_loss=pair,
                paired_win=float((difference > 0).mean()),
                paired_tie=float((difference == 0).mean()),
                system_auc=roc_auc_score(
                    np.r_[np.zeros(len(ids)), np.ones(len(ids))],
                    np.r_[a["score"], b["score"]],
                ),
            )
            row.update(
                {"difference_" + k: v for k, v in dose_quantiles(difference).items()}
            )
            for k, arr in normal.items():
                row.update(
                    {"normal_" + k + "_" + q: v for q, v in dose_quantiles(arr).items()}
                )
            for k in a:
                for label, o in (("preserve", a), ("disrupt", b)):
                    row[label + "_" + k + "_mean"] = float(o[k].mean())
            rows.append(row)
            for label, o in (("normal", normal), ("preserve", a), ("disrupt", b)):
                banks.update(
                    {
                        domain + "_" + role + "_" + label + "_" + k: v
                        for k, v in o.items()
                    }
                )
    np.savez_compressed(dst / "source_scores.npz", **banks)
    pd.DataFrame(rows).to_csv(dst / "source_validation.csv", index=False)
    write(
        dst / "source_receipt.json",
        dict(
            state=name,
            weight=digest(path) if path else m.identity,
            bank=digest(dst / "source_scores.npz"),
            seconds=time.monotonic() - tic,
        ),
    )
    print("source evaluated", name, flush=True)


@torch.no_grad()
def dose_mechanism(name, *, model=None, directory=None, weight_identity=None):
    from .anchored_probe import records
    from .operating_probe import regime
    from sklearn.metrics import roc_auc_score

    dst = Path(directory) if directory is not None else DOSE / "evaluation" / name
    if (dst / "mechanism_receipt.json").exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    path = dict(dose_states())[name] if model is None else None
    m = dose_model(path) if model is None else model
    rows, physical = [], []
    tic = time.monotonic()
    for bank, start, ps in (
        ("archived", 680001, 721031),
        ("resampled", 848021, 948031),
        ("fresh", 1204064, 1240192),
    ):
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
                out = dose_measure(m, x, rc)
                vals[view] = out
                physical.append(
                    dict(
                        state=name,
                        bank=bank,
                        lag=lag,
                        noise=noise,
                        view=view,
                        n=len(x),
                        **{
                            k + "_" + q: v
                            for k, arr in out.items()
                            for q, v in dose_quantiles(arr).items()
                        },
                    )
                )
            for pos, neg in (
                (("violation", "propagated"), ("propagated", "clean"))
                if platform
                else (("weak", "clean"), ("delay", "propagated"))
            ):
                for stat in ("score", "local_innovation_nll", "local_conditional_nll"):
                    a, b = vals[pos][stat], vals[neg][stat]
                    delta = a - b
                    rows.append(
                        dict(
                            state=name,
                            bank=bank,
                            lag=lag,
                            noise=noise,
                            stat=stat,
                            contrast=pos + "-" + neg,
                            n_per_view=len(a),
                            auc=roc_auc_score(
                                np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]
                            ),
                            paired_win=float((delta > 0).mean()),
                            **{
                                "difference_" + k: v
                                for k, v in dose_quantiles(delta).items()
                            },
                        )
                    )
    pd.DataFrame(rows).to_csv(dst / "mechanism.csv", index=False)
    pd.DataFrame(physical).to_csv(dst / "mechanism_physical.csv", index=False)
    write(
        dst / "mechanism_receipt.json",
        dict(
            state=name,
            weight=weight_identity
            if weight_identity is not None
            else digest(path)
            if path
            else m.identity,
            seconds=time.monotonic() - tic,
        ),
    )
    print("mechanism evaluated", name, flush=True)


def dose_collect():
    names = [name for name, _ in dose_states()]
    for file in ("source_validation", "mechanism", "mechanism_physical"):
        rows = [
            pd.read_csv(DOSE / "evaluation" / name / (file + ".csv")) for name in names
        ]
        pd.concat(rows, ignore_index=True).to_csv(DOSE / (file + ".csv"), index=False)
    local_rows = []
    for name in names:
        with np.load(DOSE / "evaluation" / name / "source_scores.npz") as bank:
            for domain in ("TEP", "HAI"):
                for role in ("fit", "select"):
                    for stat in (
                        "local_innovation_nll",
                        "local_conditional_nll",
                        "local_mse",
                    ):
                        pr = bank[domain + "_" + role + "_preserve_" + stat]
                        di = bank[domain + "_" + role + "_disrupt_" + stat]
                        from sklearn.metrics import roc_auc_score

                        local_rows.append(
                            dict(
                                state=name,
                                domain=domain,
                                role=role,
                                stat=stat,
                                n=len(pr),
                                paired_win=float((di > pr).mean()),
                                auc=roc_auc_score(
                                    np.r_[np.zeros(len(pr)), np.ones(len(di))],
                                    np.r_[pr, di],
                                ),
                                **{
                                    "difference_" + k: v
                                    for k, v in dose_quantiles(di - pr).items()
                                },
                            )
                        )
    pd.DataFrame(local_rows).to_csv(DOSE / "local_pairs.csv", index=False)
    curve = []
    receipts = []
    costs = []
    for a in ("P", "C"):
        dst = DOSE / "models" / a
        j = json.loads((dst / "receipt.json").read_text())
        receipts.append({k: v for k, v in j.items() if k != "curve"})
        for row in j["curve"]:
            for i, domain in enumerate(("TEP", "HAI")):
                curve.append(
                    dict(
                        arm=a,
                        domain=domain,
                        selected=j["selected"],
                        step=row["step"],
                        normal=row["normal"][i],
                        pair=row["pair"][i],
                        difference=row["difference"][i],
                        normal_excess=row["normal_excess"][i],
                        qualified=row["per_source_qualified"][i],
                        global_eligible=row["eligible"],
                        objective=row["objective"],
                    )
                )
        costs.append(dict(stage="fit_" + a, seconds=j["seconds"]))
    pd.DataFrame(curve).to_csv(DOSE / "source_curves.csv", index=False)
    pd.DataFrame(receipts).to_csv(DOSE / "source_manifest.csv", index=False)
    for pattern in ("interventions", "intervention_panels"):
        pd.concat(
            [pd.read_csv(DOSE / (pattern + "_" + a + ".csv")) for a in ("P", "C")],
            ignore_index=True,
        ).to_csv(DOSE / (pattern + ".csv"), index=False)
    for pattern in (
        "calibration.json",
        "intervention_receipt_*.json",
        "evaluation/*/*_receipt.json",
    ):
        for path in DOSE.glob(pattern):
            j = json.loads(path.read_text())
            if "seconds" in j:
                costs.append(
                    dict(stage=str(path.relative_to(DOSE)), seconds=j["seconds"])
                )
    c = pd.DataFrame(costs)
    c["A40_process_hours"] = c.seconds / 3600
    c.to_csv(DOSE / "cost.csv", index=False)
    print("P/C and all fixed-source diagnostics complete", flush=True)


# Fixed C880 continuation: one shared source plan, two U objectives and source-only S.
C880_RUN = OUT / "c880"
C880_CHECKPOINT = DOSE / "models" / "C" / "selected.pt"
C880_SHA = "a3b0e80ffe188450675fe4ba2eab8fcc345697dc2b9308a6c63cc67e6b15dd1f"
C880_WEIGHT = 59.691667556762695
C880_SCALE = 1.14815354347229


def c880_model(path=None):
    assert digest(C880_CHECKPOINT) == C880_SHA
    m = dose_model(C880_CHECKPOINT if path is None else path)
    assert sum(p.numel() for p in m.parameters() if p.requires_grad) == 7484
    return m


def c880_tasks():
    tasks = sorted(
        p.name
        for p in (ROOT / "inputs").iterdir()
        if p.name in ("PSM", "SWAT") or p.name.startswith("machine-")
    )
    assert len(tasks) == 30 and sum(t.startswith("machine-") for t in tasks) == 28
    return tasks


def c880_array_hash(x):
    import hashlib

    a = (
        x.detach().cpu().contiguous().numpy()
        if isinstance(x, torch.Tensor)
        else np.ascontiguousarray(x)
    )
    return hashlib.sha256(a.tobytes()).hexdigest()


def c880_prepare():
    dst = C880_RUN / "shared_source_plan.pt"
    if dst.exists():
        return
    C880_RUN.mkdir(parents=True, exist_ok=True)
    tic = time.monotonic()
    assert digest(C880_CHECKPOINT) == C880_SHA
    cfg = json.loads((DOSE / "calibration.json").read_text())
    data, sources = pool(), raw_replay()
    assert cfg["lambda_star"] == C880_WEIGHT and data["scale"] == C880_SCALE
    rng = np.random.default_rng(90127)
    normal = np.stack(
        [[rng.integers(len(x), size=8) for x in sources] for _ in range(2000)]
    )
    rp = np.random.default_rng(98131)
    masks = [v["relation"][2].cpu() for v in data["fit"]]
    pairs_ix = np.stack(
        [rp.choice(mask.nonzero().flatten().numpy(), size=(2000, 4)) for mask in masks],
        axis=1,
    )
    rates = np.array([1e-4 * min(1, (j + 1) / 200) for j in range(2000)])
    torch.save(
        dict(
            banks=[s.cpu() for s in sources],
            normal=normal,
            pairs=pairs_ix,
            masks=masks,
            rates=rates,
        ),
        dst,
    )
    metadata = dict(
        C880=C880_SHA,
        lambda_star=C880_WEIGHT,
        scale=C880_SCALE,
        pool=digest(OUT / "source_pool.pt"),
        shared_plan=digest(dst),
        bank_hashes=[c880_array_hash(s) for s in sources],
        mask_hashes=[c880_array_hash(m) for m in masks],
        normal_indices=c880_array_hash(normal),
        pair_indices=c880_array_hash(pairs_ix),
        learning_rates=c880_array_hash(rates),
        steps=2000,
        normal_per_source_per_step=8,
        pairs_per_source_per_step=4,
        normal_seed=90127,
        pair_seed=98131,
        seconds=time.monotonic() - tic,
    )
    write(C880_RUN / "plan.json", metadata)
    cols = {"step": np.arange(1, 2001), "lr": rates}
    for d, domain in enumerate(("TEP", "HAI")):
        cols.update({f"{domain}_normal_{j}": normal[:, d, j] for j in range(8)})
        cols.update({f"{domain}_pair_{j}": pairs_ix[:, d, j] for j in range(4)})
    pd.DataFrame(cols).to_csv(C880_RUN / "source_plan.csv", index=False)
    print("shared plan sealed", metadata, flush=True)


@lru_cache(1)
def c880_shared():
    meta = json.loads((C880_RUN / "plan.json").read_text())
    assert meta["C880"] == C880_SHA and meta["lambda_star"] == C880_WEIGHT
    assert digest(C880_RUN / "shared_source_plan.pt") == meta["shared_plan"]
    assert digest(OUT / "source_pool.pt") == meta["pool"]
    shared = torch.load(C880_RUN / "shared_source_plan.pt", weights_only=False)
    data = pool()
    for mask, item in zip(shared["masks"], data["fit"]):
        assert torch.equal(mask, item["relation"][2].cpu())
    shared["banks"] = [b.cuda() for b in shared["banks"]]
    shared["normal"] = torch.tensor(shared["normal"], device="cuda")
    shared["pairs"] = torch.tensor(shared["pairs"], device="cuda")
    return shared, data, meta


def c880_source_values(step, retain):
    shared, data, _ = c880_shared()
    out = [bank[shared["normal"][step, j]] for j, bank in enumerate(shared["banks"])]
    if retain:
        for j, item in enumerate(data["fit"]):
            a, b, _ = item["relation"]
            ids = shared["pairs"][step, j]
            out.extend((a[ids], b[ids]))
    return out


def c880_terms(m, values, *, source_only):
    offset = 0 if source_only else 1
    target = m.flat.new_zeros(()) if source_only else m(values[0]).mean()
    source = 0.5 * sum(m(values[offset + j]).mean() for j in (0, 1))
    pair = m.flat.new_zeros(())
    if len(values) > offset + 2:
        pair = 0.5 * sum(
            C880_SCALE
            * F.softplus(1 + (m(values[j]) - m(values[j + 1])) / C880_SCALE).mean()
            for j in (offset + 2, offset + 4)
        )
    return target, source, pair


def c880_target(task):
    from .target_response_run import windows

    cfg = json.loads((ROOT / "inputs" / task / "identity.json").read_text())
    assert digest(ROOT / "inputs" / task / "numeric.npy") == cfg["numeric"]
    assert digest(ROOT / "inputs" / task / "plan.npz") == cfg["plan"]
    with np.load(ROOT / "inputs" / task / "plan.npz") as z:
        plan = z["u"].copy()
    assert plan.shape == (2000, 16)
    raw = torch.tensor(np.load(ROOT / "inputs" / task / "numeric.npy"), device="cuda")
    ends, inverse = np.unique(plan - cfg["origin"], return_inverse=True)
    target = windows(raw, ends)
    return cfg, target, torch.tensor(inverse.reshape(plan.shape), device="cuda")


def c880_check():
    shared, _, meta = c880_shared()
    _, target, indices = c880_target("PSM")
    records = []
    for mode in ("ordinary", "retain", "S"):
        source_only = mode == "S"
        retain = mode != "ordinary"
        values = c880_source_values(0, retain)
        if not source_only:
            values = [target[indices[0]]] + values
        m = c880_model()
        saved = {n: v.detach().clone() for n, v in m.state_dict().items()}
        eager = copy.deepcopy(m)
        weight = C880_WEIGHT if retain else 0.0
        graph = GraphUpdate(
            m, values, C880_SCALE, retain, pair_weight=weight, source_only=source_only
        )
        assert all(torch.equal(v, saved[n]) for n, v in m.state_dict().items())
        assert all(
            not bool(v.any())
            for st in graph.opt.state.values()
            for v in st.values()
            if isinstance(v, torch.Tensor)
        )
        opt = torch.optim.AdamW(eager.parameters(), lr=1e-4, weight_decay=1e-4)
        terms = c880_terms(eager, values, source_only=source_only)
        expected = float((terms[0] + terms[1] + weight * terms[2]).detach())
        for j in range(3):
            rate = float(shared["rates"][j])
            opt.param_groups[0]["lr"] = rate
            opt.zero_grad()
            t, s, p = c880_terms(eager, values, source_only=source_only)
            loss = t + s + weight * p
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                eager.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
            graph.update(values, rate)
            if j == 0:
                first = dict(
                    target=float(graph.target_loss),
                    source=float(graph.source_loss),
                    pair_unweighted=float(graph.pair_loss),
                    lambda_star=weight,
                    expected=expected,
                    captured=float(graph.loss),
                    eager_norm=float(norm),
                    captured_norm=float(graph.preclip),
                )
                assert abs(first["captured"] - expected) < 2e-4
                assert (
                    abs(
                        first["captured"]
                        - (
                            first["target"]
                            + first["source"]
                            + weight * first["pair_unweighted"]
                        )
                    )
                    < 2e-4
                )
        delta = max(
            float((p - q).abs().max())
            for p, q in zip(m.parameters(), eager.parameters())
        )
        assert delta < 3e-5, (mode, delta)
        torch.testing.assert_close(m(values[0]), eager(values[0]), rtol=1e-4, atol=2e-5)
        tic = time.monotonic()
        for _ in range(100):
            graph.update(values, 1e-4)
        torch.cuda.synchronize()
        per_step = (time.monotonic() - tic) / 100
        records.append(
            dict(
                mode=mode,
                source_only=source_only,
                target_forward=not source_only,
                initial_restored_exactly=True,
                adam_reset=True,
                parameter_max_error=delta,
                seconds_per_update=per_step,
                **first,
            )
        )
        del graph, m, eager, opt
        import gc

        gc.collect()
        torch.cuda.empty_cache()
    # The inherited receiver isolation is retained on the new starting checkpoint.
    m = c880_model()
    x = target[indices[0]][:4]
    with torch.no_grad():
        _, mu, _, raw = m(x, True)
        errors = []
        for c in (0, 3, x.size(-1) - 1):
            altered = x.clone()
            altered[:, 64:, c] += 13
            _, mm, _, rr = m(altered, True)
            errors.extend(
                [
                    float((mm[:, c] - mu[:, c]).abs().max()),
                    float((rr[4][:, c] - raw[4][:, c]).abs().max()),
                ]
            )
    assert max(errors) < 2e-5, errors
    write(
        C880_RUN / "check.json",
        dict(
            source=C880_SHA,
            plan=meta["shared_plan"],
            modes=records,
            hidden_error=max(errors),
            parameters=7484,
        ),
    )
    print(records, flush=True)


def c880_train(task, mode):
    assert mode in ("ordinary", "retain", "S")
    source_only = mode == "S"
    assert (task is None) == source_only
    dst = C880_RUN / "models" / ("shared_S" if source_only else task + "/" + mode)
    if (dst / "trained.json").exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    shared, _, meta = c880_shared()
    m = c880_model()
    if not source_only:
        cfg, target, indices = c880_target(task)
    else:
        cfg = None
    retain = mode != "ordinary"
    weight = C880_WEIGHT if retain else 0.0

    def values(step):
        src = c880_source_values(step, retain)
        return src if source_only else [target[indices[step]]] + src

    initial = {n: v.detach().clone() for n, v in m.state_dict().items()}
    tic = time.monotonic()
    graph = GraphUpdate(
        m, values(0), C880_SCALE, retain, pair_weight=weight, source_only=source_only
    )
    assert all(torch.equal(v, initial[n]) for n, v in m.state_dict().items())
    assert all(
        not bool(v.any())
        for st in graph.opt.state.values()
        for v in st.values()
        if isinstance(v, torch.Tensor)
    )
    trace = []
    for step in range(2000):
        vv = values(step)
        rate = float(shared["rates"][step])
        if (
            mode == "retain"
            and task in ("PSM", "SWAT", "machine-2-3")
            and step in (0, 1000)
        ):
            graph.rate.fill_(rate)
            torch.save(
                dict(
                    model=m.state_dict(),
                    optimizer=graph.opt.state_dict(),
                    values=[v.cpu() for v in vv],
                    attempt=step + 1,
                    task=task,
                    lr=rate,
                    source_plan=meta["shared_plan"],
                    lambda_star=weight,
                ),
                dst / f"before{step + 1}.pt",
            )
        graph.update(vv, rate)
        if step % 100 == 0 or step == 1999:
            rec = dict(
                step=step + 1,
                loss=float(graph.loss),
                preclip=float(graph.preclip),
                target=float(graph.target_loss),
                source=float(graph.source_loss),
                pair_unweighted=float(graph.pair_loss),
                pair_weight=weight,
                lr=rate,
            )
            assert all(
                np.isfinite(rec[k])
                for k in ("loss", "preclip", "target", "source", "pair_unweighted")
            )
            assert abs(
                rec["loss"]
                - (rec["target"] + rec["source"] + weight * rec["pair_unweighted"])
            ) < max(2e-4, abs(rec["loss"]) * 2e-6)
            trace.append(rec)
            print(task or "shared", mode, step + 1, rec, flush=True)
    torch.cuda.synchronize()
    steps = {float(st["step"]) for st in graph.opt.state.values() if "step" in st}
    assert steps == {2000.0}, steps
    torch.save(m.state_dict(), dst / "final.pt")
    write(
        dst / "trained.json",
        dict(
            task=task,
            mode=mode,
            source=C880_SHA,
            source_plan=meta["shared_plan"],
            target_plan=None if source_only else cfg["plan"],
            target_input=None if source_only else cfg["numeric"],
            target_forward=not source_only,
            pair_weight=weight,
            scale=C880_SCALE,
            steps=2000,
            parameters=7484,
            init_restored=True,
            adam_fresh=True,
            optimizer_steps=sorted(steps),
            trace=trace,
            sha=digest(dst / "final.pt"),
            seconds=time.monotonic() - tic,
        ),
    )
    del graph, m
    import gc

    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def c880_score(task):
    from .target_response_run import windows

    dst = C880_RUN / "scores" / task
    if (dst / "receipt.json").exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    assert (C880_RUN / "models/shared_S/trained.json").exists()
    cfg = json.loads((ROOT / "inputs" / task / "identity.json").read_text())
    assert digest(ROOT / "inputs" / task / "numeric.npy") == cfg["numeric"]
    paths = {
        mode: C880_RUN / "models" / task / mode / "final.pt"
        for mode in ("ordinary", "retain")
    }
    paths["S"] = C880_RUN / "models/shared_S/final.pt"
    models = {
        "Z": c880_model(),
        **{mode: c880_model(path) for mode, path in paths.items()},
    }
    raw = torch.tensor(np.load(ROOT / "inputs" / task / "numeric.npy"), device="cuda")
    tic = time.monotonic()
    scores = {}
    lo = min(a for a, b in cfg["panels"].values())
    hi = max(b for a, b in cfg["panels"].values())
    for start in range(lo, hi, 160):
        stop = min(start + 160, hi)
        x = windows(raw, np.arange(start, stop) - cfg["origin"])
        for mode, m in models.items():
            panels = cfg["panels"] if mode == "Z" else {"query": cfg["panels"]["query"]}
            if not any(max(a, start) < min(b, stop) for a, b in panels.values()):
                continue
            out = m(x).cpu().numpy()
            assert np.isfinite(out).all()
            for panel, (a, b) in panels.items():
                if max(a, start) < min(b, stop):
                    scores.setdefault(mode + "_" + panel, []).append(
                        out[max(a, start) - start : min(b, stop) - start]
                    )
    arrays = {k: np.concatenate(v) for k, v in scores.items()}
    for key, a in arrays.items():
        panel = key.rsplit("_", 1)[1]
        assert len(a) == cfg["panels"][panel][1] - cfg["panels"][panel][0]
    p, q = cfg["panels"]["public"], cfg["panels"]["query"]
    if p[0] <= q[0] and q[1] <= p[1]:
        np.testing.assert_array_equal(
            arrays["Z_query"], arrays["Z_public"][q[0] - p[0] : q[1] - p[0]]
        )
    np.savez_compressed(dst / "scores.npz", **arrays)
    write(
        dst / "receipt.json",
        dict(
            task=task,
            variant="C880",
            seed=2025,
            input=cfg,
            source=C880_SHA,
            parent=models["Z"].identity,
            weights={k: digest(v) for k, v in paths.items()},
            shared_source_plan=json.loads((C880_RUN / "plan.json").read_text())[
                "shared_plan"
            ],
            bank=digest(dst / "scores.npz"),
            seconds=time.monotonic() - tic,
        ),
    )
    print("score bank sealed", task, flush=True)
    del models, raw
    import gc

    gc.collect()
    torch.cuda.empty_cache()


def c880_reuse_z():
    import shutil

    dst = C880_RUN / "diagnostics/shared/Z"
    if (dst / "source_receipt.json").exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    src = DOSE / "evaluation/C_880"
    pd.read_csv(src / "source_validation.csv").query("role=='select'").to_csv(
        dst / "source_validation.csv", index=False
    )
    for name in ("mechanism.csv", "mechanism_physical.csv"):
        shutil.copy2(src / name, dst / name)
    for name in ("source_receipt.json", "mechanism_receipt.json"):
        write(
            dst / name,
            dict(
                source=C880_SHA,
                reused_from=str(src / name),
                seconds=0.0,
                no_new_forward=True,
            ),
        )


@torch.no_grad()
def c880_probe(task, mode):
    from sklearn.metrics import roc_auc_score

    dst = C880_RUN / "diagnostics" / task / mode
    if (dst / "source_receipt.json").exists() and (
        dst / "mechanism_receipt.json"
    ).exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    path = (
        C880_RUN
        / "models"
        / ("shared_S" if mode == "S" else task + "/" + mode)
        / "final.pt"
    )
    m = c880_model(path)
    tic = time.monotonic()
    rows = []
    for domain, item in zip(("TEP", "HAI"), held_pool()):
        clean = dose_measure(m, item["clean"])
        a, b, mask = item["relation"]
        ids = mask.nonzero().flatten()
        rc = (b[ids] - a[ids]).square().sum(1).argmax(-1)
        pr, di = dose_measure(m, a[ids], rc), dose_measure(m, b[ids], rc)
        delta = di["score"] - pr["score"]
        row = dict(
            state=task + "_" + mode,
            role="select",
            domain=domain,
            normal_n=len(item["clean"]),
            pair_n=len(ids),
            pair_loss=float(
                (C880_SCALE * np.logaddexp(0, 1 - delta / C880_SCALE)).mean()
            ),
            paired_win=float((delta > 0).mean()),
            system_auc=roc_auc_score(
                np.r_[np.zeros(len(ids)), np.ones(len(ids))],
                np.r_[pr["score"], di["score"]],
            ),
        )
        row.update({"difference_" + k: v for k, v in dose_quantiles(delta).items()})
        for k, arr in clean.items():
            row.update(
                {"normal_" + k + "_" + q: v for q, v in dose_quantiles(arr).items()}
            )
        rows.append(row)
    pd.DataFrame(rows).to_csv(dst / "source_validation.csv", index=False)
    write(
        dst / "source_receipt.json",
        dict(
            task=task,
            mode=mode,
            source=C880_SHA,
            weight=digest(path),
            seconds=time.monotonic() - tic,
        ),
    )
    dose_mechanism(
        task + "_" + mode, model=m, directory=dst, weight_identity=digest(path)
    )
    del m
    import gc

    gc.collect()
    torch.cuda.empty_cache()


def c880_queue(j):
    assert j in range(4)
    if j == 3:
        c880_train(None, "S")
        c880_probe("shared", "S")
        c880_reuse_z()
    for task in c880_tasks()[j::4]:
        c880_train(task, "ordinary")
        c880_train(task, "retain")
        while not (C880_RUN / "models/shared_S/trained.json").exists():
            time.sleep(2)
        c880_score(task)
        for mode in ("ordinary", "retain"):
            c880_probe(task, mode)
        print("completed task", task, flush=True)


def c880_distributions(path):
    """Labels are opened only after the fixed numerical bank has been sealed."""
    from .measure import labels
    from scipy.stats import rankdata

    if (path.parent / "distributions.csv").exists():
        return
    cfg = json.loads(path.read_text())
    assert digest(path.parent / "scores.npz") == cfg["bank"]
    y = np.asarray(labels(cfg["task"]), dtype=np.int64)
    prefix = np.r_[0, np.cumsum(y)]
    distribution, events = [], []
    with np.load(path.parent / "scores.npz") as z:
        for key in z.files:
            mode, panel = key.rsplit("_", 1)
            a, b = cfg["input"]["panels"][panel]
            score = z[key]
            ends = np.arange(a, b)
            endpoint = y[a:b] > 0
            block = (prefix[ends + 1] - prefix[ends - 7]) == 0
            footprint = (prefix[ends + 1] - prefix[ends - 71]) == 0
            groups = {
                "all": np.ones(len(score), dtype=bool),
                "event_endpoint": endpoint,
                "normal_endpoint": ~endpoint,
                "normal_current8": block,
                "normal_footprint72": footprint,
            }
            rank = rankdata(score) / len(score)
            for group, mask in groups.items():
                if not mask.any():
                    distribution.append(
                        dict(task=cfg["task"], mode=mode, panel=panel, group=group, n=0)
                    )
                else:
                    distribution.append(
                        dict(
                            task=cfg["task"],
                            mode=mode,
                            panel=panel,
                            group=group,
                            n=int(mask.sum()),
                            rank_mean=float(rank[mask].mean()),
                            **dose_quantiles(score[mask]),
                        )
                    )
            starts = np.flatnonzero(np.diff(np.r_[0, y, 0]) == 1)
            stops = np.flatnonzero(np.diff(np.r_[0, y, 0]) == -1)
            for lo, hi in zip(starts, stops):
                left, right = max(a, lo), min(b, hi)
                if left >= right:
                    continue
                v = score[left - a : right - a]
                r = rank[left - a : right - a]
                events.append(
                    dict(
                        task=cfg["task"],
                        mode=mode,
                        panel=panel,
                        event_start=int(lo),
                        event_stop=int(hi),
                        evaluated_start=int(left),
                        evaluated_stop=int(right),
                        complete_event=lo >= a and hi <= b,
                        n=len(v),
                        score_mean=float(v.mean()),
                        score_median=float(np.median(v)),
                        rank_mean=float(r.mean()),
                        rank_q10=float(np.quantile(r, 0.1)),
                        rank_q90=float(np.quantile(r, 0.9)),
                    )
                )
    pd.DataFrame(distribution).to_csv(path.parent / "distributions.csv", index=False)
    pd.DataFrame(events).to_csv(path.parent / "events.csv", index=False)


def c880_labelwork(path):
    from .revision_metrics import measure

    measure(path)
    c880_distributions(path)
    return str(path)


def c880_collect():
    from concurrent.futures import ProcessPoolExecutor

    tic = time.monotonic()
    done = set()
    pending = {}
    expected = [C880_RUN / "scores" / task / "receipt.json" for task in c880_tasks()]
    with ProcessPoolExecutor(max_workers=8) as ex:
        while len(done) < 30:
            for path in expected:
                if path.exists() and path not in done and path not in pending:
                    pending[path] = ex.submit(c880_labelwork, path)
            for path in list(pending):
                if pending[path].done():
                    pending.pop(path).result()
                    done.add(path)
            if len(done) < 30:
                print(
                    "sealed/label-evaluated",
                    sum(p.exists() for p in expected),
                    len(done),
                    flush=True,
                )
                time.sleep(10)
    for file in ("metrics", "distributions", "events"):
        pd.concat(
            [pd.read_csv(p.parent / (file + ".csv")) for p in expected],
            ignore_index=True,
        ).to_csv(
            C880_RUN / ("entity.csv" if file == "metrics" else file + ".csv"),
            index=False,
        )
    while len(list((C880_RUN / "diagnostics").glob("*/*/mechanism_receipt.json"))) < 62:
        time.sleep(5)
    for file in ("source_validation", "mechanism", "mechanism_physical"):
        rows = []
        for path in sorted((C880_RUN / "diagnostics").glob("*/*/" + file + ".csv")):
            u = pd.read_csv(path)
            u["task"] = path.parent.parent.name
            u["mode"] = path.parent.name
            rows.append(u)
        pd.concat(rows, ignore_index=True).to_csv(
            C880_RUN / (file + ".csv"), index=False
        )
    manifests = []
    traces = []
    for path in (C880_RUN / "models").rglob("trained.json"):
        r = json.loads(path.read_text())
        manifests.append({k: v for k, v in r.items() if k != "trace"})
        for row in r["trace"]:
            traces.append(dict(task=r["task"] or "shared", mode=r["mode"], **row))
    assert len(manifests) == 61 and all(
        r["source"] == C880_SHA and r["steps"] == 2000 for r in manifests
    )
    pd.DataFrame(manifests).to_csv(C880_RUN / "training_manifest.csv", index=False)
    pd.DataFrame(traces).to_csv(C880_RUN / "training_trace.csv", index=False)
    rows = []
    for path in expected:
        r = json.loads(path.read_text())
        rows.append(
            dict(
                task=r["task"],
                source=r["source"],
                input=r["input"]["numeric"],
                target_plan=r["input"]["plan"],
                source_plan=r["shared_source_plan"],
                scores=r["bank"],
                seconds=r["seconds"],
                **r["weights"],
            )
        )
    pd.DataFrame(rows).to_csv(C880_RUN / "identities.csv", index=False)
    costs = []
    for r in manifests:
        costs.append(
            dict(
                stage="training",
                task=r["task"] or "shared",
                mode=r["mode"],
                seconds=r["seconds"],
            )
        )
    costs.extend(
        dict(stage="target_scoring", task=r["task"], mode="all", seconds=r["seconds"])
        for r in rows
    )
    for path in (C880_RUN / "diagnostics").glob("*/*/*_receipt.json"):
        r = json.loads(path.read_text())
        costs.append(
            dict(
                stage=path.name,
                task=path.parent.parent.name,
                mode=path.parent.name,
                seconds=r["seconds"],
            )
        )
    c = pd.DataFrame(costs)
    c["A40_process_hours"] = c.seconds / 3600
    c.to_csv(C880_RUN / "stage_cost.csv", index=False)
    write(
        C880_RUN / "collect_receipt.json",
        dict(
            cpu_collection_wall_seconds=time.monotonic() - tic,
            source=C880_SHA,
            U_endpoints=60,
            S_endpoints=1,
            banks=30,
            metric_rows=150,
            source_mechanism_endpoints=62,
        ),
    )
    print("C880 fixed matrix collected", flush=True)


def c880_counterfactuals():
    tic = time.monotonic()
    data = {"select": held_pool(), "scale": C880_SCALE}
    rows, panels = [], []
    for task in ("PSM", "SWAT", "machine-2-3"):
        for attempt in (1, 1001):
            path = C880_RUN / "models" / task / "retain" / f"before{attempt}.pt"
            state = torch.load(path, weights_only=False, map_location="cuda")
            assert state["lambda_star"] == C880_WEIGHT
            assert {float(v["step"]) for v in state["optimizer"]["state"].values()} == {
                attempt - 1.0
            }
            values = state["values"]
            m = c880_model()
            m.load_state_dict(state["model"])
            params = list(m.parameters())
            t, s, p = c880_terms(m, values, source_only=False)
            gn = torch.autograd.grad(t + s, params, allow_unused=True)
            gp = torch.autograd.grad(p, params, allow_unused=True)
            before = {n: v.detach().clone() for n, v in m.named_parameters()}
            baseline = dose_simple_panel(m, data)
            updates = {}
            for label, coefficient in (("ordinary", 0.0), ("retain", C880_WEIGHT)):
                clone = c880_model()
                clone.load_state_dict(state["model"])
                opt = torch.optim.AdamW(
                    clone.parameters(),
                    lr=state["lr"],
                    weight_decay=1e-4,
                    capturable=True,
                )
                opt.load_state_dict(copy.deepcopy(state["optimizer"]))
                opt.zero_grad()
                a, b, c = c880_terms(
                    clone, values if coefficient else values[:3], source_only=False
                )
                loss = a + b + coefficient * c
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    clone.parameters(), 1, error_if_nonfinite=True
                )
                opt.step()
                updates[label] = {
                    n: v.detach() - before[n] for n, v in clone.named_parameters()
                }
                after = dose_simple_panel(clone, data)
                for domain in after:
                    panels.append(
                        dict(
                            task=task,
                            attempt=attempt,
                            update=label,
                            domain=domain,
                            loss=float(loss.detach()),
                            unclipped_norm=float(norm),
                            **{k + "_before": v for k, v in baseline[domain].items()},
                            **{k + "_after": v for k, v in after[domain].items()},
                        )
                    )
            for group in ["all"] + sorted({dose_group(n) for n in before}):
                ids = [
                    i
                    for i, (n, _) in enumerate(m.named_parameters())
                    if group == "all" or dose_group(n) == group
                ]
                names = [n for i, (n, _) in enumerate(m.named_parameters()) if i in ids]
                nvec = torch.cat(
                    [
                        (
                            torch.zeros_like(params[i]) if gn[i] is None else gn[i]
                        ).flatten()
                        for i in ids
                    ]
                )
                pvec = torch.cat(
                    [
                        (
                            torch.zeros_like(params[i]) if gp[i] is None else gp[i]
                        ).flatten()
                        for i in ids
                    ]
                )
                u = torch.cat([updates["ordinary"][n].flatten() for n in names])
                v = torch.cat([updates["retain"][n].flatten() for n in names])
                rows.append(
                    dict(
                        task=task,
                        attempt=attempt,
                        group=group,
                        lambda_star=C880_WEIGHT,
                        normal_target_plus_source_norm=float(nvec.norm()),
                        source_pair_norm=float(pvec.norm()),
                        gradient_cosine=float(F.cosine_similarity(nvec, pvec, dim=0)),
                        weighted_gradient_ratio=float(
                            C880_WEIGHT * pvec.norm() / nvec.norm().clamp_min(1e-12)
                        ),
                        ordinary_update=float(u.norm()),
                        retained_update=float(v.norm()),
                        update_difference=float((v - u).norm()),
                        relative_update_difference=float(
                            (v - u).norm() / u.norm().clamp_min(1e-12)
                        ),
                        update_cosine=float(F.cosine_similarity(u, v, dim=0)),
                    )
                )
            del m, clone, opt
    pd.DataFrame(rows).to_csv(C880_RUN / "optimizer_interventions.csv", index=False)
    pd.DataFrame(panels).to_csv(
        C880_RUN / "optimizer_functional_effects.csv", index=False
    )
    write(
        C880_RUN / "optimizer_intervention_receipt.json",
        dict(
            seconds=time.monotonic() - tic,
            tasks=["PSM", "SWAT", "machine-2-3"],
            attempts=[1, 1001],
            diagnostic_clones_not_written_back=True,
        ),
    )


def c880_watch():
    """Linux worker process-time accounting, distinct from nested stage timings."""
    import os

    ticks = os.sysconf("SC_CLK_TCK")
    workers = json.loads((C880_RUN / "worker_pids.json").read_text())
    starts = {}
    for key, pid in workers.items():
        text = Path(f"/proc/{pid}/stat").read_text()
        starts[key] = int(text[text.rfind(")") + 2 :].split()[19]) / ticks
    rows = []
    while starts:
        for key in list(starts):
            pid = workers[key]
            p = Path(f"/proc/{pid}/stat")
            terminal = not p.exists()
            if not terminal:
                text = p.read_text()
                terminal = text[text.rfind(")") + 2 :].split()[0] == "Z"
            if terminal:
                seconds = time.clock_gettime(time.CLOCK_BOOTTIME) - starts.pop(key)
                rows.append(
                    dict(
                        worker=int(key),
                        process_seconds=seconds,
                        A40_process_hours=seconds / 3600,
                        endpoint_detection_uncertainty_seconds=1,
                    )
                )
        if starts:
            time.sleep(1)
    pd.DataFrame(rows).sort_values("worker").to_csv(
        C880_RUN / "worker_cost.csv", index=False
    )
    print("all queue worker lifetimes recorded", flush=True)


def c880_verify():
    tic = time.monotonic()
    meta = json.loads((C880_RUN / "plan.json").read_text())
    assert digest(C880_CHECKPOINT) == C880_SHA
    assert digest(C880_RUN / "shared_source_plan.pt") == meta["shared_plan"]
    shared = torch.load(C880_RUN / "shared_source_plan.pt", weights_only=False)
    assert c880_array_hash(shared["normal"]) == meta["normal_indices"]
    assert c880_array_hash(shared["pairs"]) == meta["pair_indices"]
    assert c880_array_hash(shared["rates"]) == meta["learning_rates"]
    for j in range(2):
        assert c880_array_hash(shared["banks"][j]) == meta["bank_hashes"][j]
        assert c880_array_hash(shared["masks"][j]) == meta["mask_hashes"][j]
        assert bool(shared["masks"][j][shared["pairs"][:, j]].all())
    paths = list((C880_RUN / "models").rglob("trained.json"))
    assert len(paths) == 61
    for path in paths:
        r = json.loads(path.read_text())
        assert r["source"] == C880_SHA and r["source_plan"] == meta["shared_plan"]
        assert r["steps"] == 2000 and r["optimizer_steps"] == [2000.0]
        assert r["init_restored"] and r["adam_fresh"] and r["parameters"] == 7484
        assert digest(path.parent / "final.pt") == r["sha"]
        assert r["trace"][0]["step"] == 1 and r["trace"][-1]["step"] == 2000
        assert r["pair_weight"] == (0.0 if r["mode"] == "ordinary" else C880_WEIGHT)
        if r["mode"] == "S":
            assert (
                r["task"] is None
                and r["target_input"] is None
                and r["target_plan"] is None
            )
            assert not r["target_forward"] and all(v["target"] == 0 for v in r["trace"])
        else:
            cfg = json.loads(
                (ROOT / "inputs" / r["task"] / "identity.json").read_text()
            )
            assert (
                r["target_plan"] == cfg["plan"] and r["target_input"] == cfg["numeric"]
            )
        for v in r["trace"]:
            assert abs(
                v["loss"]
                - v["target"]
                - v["source"]
                - r["pair_weight"] * v["pair_unweighted"]
            ) < max(2e-4, abs(v["loss"]) * 2e-6)
    banks = list((C880_RUN / "scores").glob("*/receipt.json"))
    assert len(banks) == 30
    for path in banks:
        r = json.loads(path.read_text())
        assert r["source"] == C880_SHA
        assert digest(path.parent / "scores.npz") == r["bank"]
        assert r["shared_source_plan"] == meta["shared_plan"]
        for mode in ("ordinary", "retain", "S"):
            ckpt = (
                C880_RUN
                / "models"
                / ("shared_S" if mode == "S" else r["task"] + "/" + mode)
                / "final.pt"
            )
            assert digest(ckpt) == r["weights"][mode]
    # One actual archived A first-batch witness checks strict replay comparability.
    cfg, target, ids = c880_target("PSM")
    values = [target[ids[0]]] + c880_source_values(0, False)
    old = chosen("A")
    with torch.no_grad():
        nt, ns, _ = c880_terms(old, values, source_only=False)
        actual = float(nt + ns)
    archived = json.loads((OUT / "banks/PSM/A_ordinary/trained.json").read_text())[
        "trace"
    ][0]["loss"]
    assert abs(actual - archived) < 2e-5, (actual, archived)
    hidden = []
    for task in ("PSM", "SWAT", "machine-2-3"):
        _, target, ids = c880_target(task)
        x = target[ids[0]][:4]
        for mode in ("ordinary", "retain"):
            m = c880_model(C880_RUN / "models" / task / mode / "final.pt")
            with torch.no_grad():
                _, mu, _, raw = m(x, True)
                for c in (0, 3, x.size(-1) - 1):
                    v = x.clone()
                    v[:, 64:, c] += 7
                    _, mm, _, rr = m(v, True)
                    error = max(
                        float((mu[:, c] - mm[:, c]).abs().max()),
                        float((raw[4][:, c] - rr[4][:, c]).abs().max()),
                    )
                    assert error < 2e-5
                    hidden.append(dict(task=task, mode=mode, receiver=c, error=error))
    t = pd.read_csv(C880_RUN / "entity.csv")
    assert len(t) == 150 and t.task.nunique() == 30 and t.check.max() < 1e-10
    oldmeta = pd.read_csv(OUT / "adaptation_manifest.csv")
    assert len(oldmeta) == 180
    for _, r in oldmeta.iterrows():
        actual = json.loads(
            (
                OUT / "banks" / r.task / (r.arm + "_" + r["mode"]) / "trained.json"
            ).read_text()
        )
        assert actual["sha"] == r.sha and actual["steps"] == 2000
    write(
        C880_RUN / "verification.json",
        dict(
            source=C880_SHA,
            new_U=60,
            new_S=1,
            sealed_banks=30,
            unchanged_archived_U=180,
            common_source_plan=meta["shared_plan"],
            archived_A_first_loss_error=abs(float(nt + ns) - archived),
            independent_AP_ROC_max_error=float(t.check.max()),
            hidden_truth_checks=hidden,
            S_target_forward=False,
            VUS="unchanged inherited pinned implementation",
            seconds=time.monotonic() - tic,
        ),
    )
    print(
        "C880 identity, formulas, axes, updates and all numerical banks verified",
        flush=True,
    )



# Direct cross-background classification; historical density experiments above are immutable.
CROSS = OUT / "cross_background"


def cross_model(path=None):
    from .cross_background import CrossBackground
    torch.manual_seed(2025)
    if path is None:
        parent_live = Live()
        m = CrossBackground(parent_live.encoder).cuda()
        m.parent_identity = parent_live.identity
        del parent_live
    else:
        m = CrossBackground().cuda()
        d = torch.load(path, weights_only=False, map_location="cuda")
        m.load_state_dict(d["state"])
        m.parent_identity = d["parent"]
    return m


def cross_save(m, path, **meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=m.state_dict(), parent=m.parent_identity, **meta), path)


def cross_prepare():
    CROSS.mkdir(parents=True, exist_ok=True)
    if (CROSS / "prepared.json").exists():
        return
    data = pool()
    rng = torch.Generator(device="cuda").manual_seed(875001)
    audit = []
    for role in ("fit", "select"):
        for d, item in enumerate(data[role]):
            pr, di, mask = item["relation"]
            ids = mask.nonzero().flatten()
            clean = item["clean"][ids]
            delta = di[ids]-clean
            support = delta != 0
            generic = torch.randn(delta.shape, generator=rng, device="cuda")*support
            energy = delta.square().sum((1, 2), keepdim=True)
            generic *= (energy / generic.square().sum((1, 2), keepdim=True).clamp_min(1e-30)).sqrt()
            assert torch.isfinite(generic).all()
            audit.append(dict(role=role, source=("TEP","HAI")[d], qualified=len(ids),
                              source_total=len(mask), support_equal=bool(torch.equal(generic != 0, support)),
                              max_relative_energy_error=float(((generic.square().sum((1,2), True)-energy).abs()/energy.clamp_min(1e-20)).max()),
                              energy_median=float(energy.median()), changed_entries_mean=float(support.float().sum((1,2)).mean())))
            data[role][d] = dict(clean=clean.cpu(), R=di[ids].cpu(),
                                G=(clean+generic).cpu(), preserve=pr[ids].cpu(), original_ids=ids.cpu())
    torch.save(data, CROSS / "pool.pt")
    rng_np = np.random.default_rng(2058)
    src = {str(d):rng_np.integers(len(data["fit"][d]["clean"]),size=(960,16)) for d in range(2)}
    rng_np = np.random.default_rng(90127)
    cont = {str(d):rng_np.integers(len(data["fit"][d]["clean"]),size=(2000,8)) for d in range(2)}
    np.savez_compressed(CROSS/"source_plan.npz", **src)
    np.savez_compressed(CROSS/"continuation_plan.npz", **cont)
    write(CROSS/"prepared.json", dict(old_pool=digest(OUT/"source_pool.pt"), pool=digest(CROSS/"pool.pt"),
          source_plan=digest(CROSS/"source_plan.npz"), continuation_plan=digest(CROSS/"continuation_plan.npz"),
          generic_seed=875001, audit=audit))
    print("Cross-background pool and matched plans sealed", audit, flush=True)


def cross_data():
    data = torch.load(CROSS/"pool.pt", weights_only=False)
    for role in ("fit","select"):
        for item in data[role]:
            for k in ("clean","R","G","preserve"):
                item[k] = item[k].cuda()
    return data


def cross_source(m, data, ids, arm, role="fit"):
    loss = 0
    for d, ix in enumerate(ids):
        item=data[role][d]
        x=torch.cat((item["clean"][ix], item[arm][ix]))
        sc=m(x)
        a,b=sc.chunk(2)
        loss=loss+.5*(F.softplus(a).mean()+F.softplus(-b).mean())
    return loss


@torch.no_grad()
def cross_evaluate(m, data, arm, role="select"):
    from sklearn.metrics import roc_auc_score
    rows=[]
    for d,item in enumerate(data[role]):
        scores={}
        for k in ("clean",arm,"preserve","R"):
            if k in scores: continue
            scores[k]=torch.cat([m(item[k][j:j+64]) for j in range(0,len(item[k]),64)]).cpu().numpy()
        normal,proxy=scores["clean"],scores[arm]
        diff=proxy-normal
        values=dict(source=("TEP","HAI")[d], role=role,
                    normal_loss=float(np.logaddexp(0,normal).mean()),
                    proxy_loss=float(np.logaddexp(0,-proxy).mean()),
                    AUC=float(roc_auc_score(np.r_[np.zeros(len(normal)),np.ones(len(proxy))],np.r_[normal,proxy])),
                    paired_win=float((diff>0).mean()), delta_mean=float(diff.mean()),delta_median=float(np.median(diff)),
                    normal_mean=float(normal.mean()),normal_q95=float(np.quantile(normal,.95)),normal_q99=float(np.quantile(normal,.99)),
                    preserve_mean=float(scores["preserve"].mean()),
                    relation_win=float((scores["R"]>scores["preserve"]).mean()),
                    relation_delta_median=float(np.median(scores["R"]-scores["preserve"])))
        values["loss"]=values["normal_loss"]+values["proxy_loss"]
        rows.append(values)
    return rows


def cross_mask(ends):
    ends=torch.as_tensor(ends,device="cuda")
    return ((ends[:,None]-ends[None]).abs()>=72)|torch.eye(len(ends),device="cuda",dtype=torch.bool)


def cross_target(task):
    cfg,target,idx=c880_target(task)
    ends=np.load(ROOT/"inputs"/task/"plan.npz")["u"]
    # Exact repeated raw windows at distinct times are also excluded as negatives.
    import hashlib
    fingerprints=[hashlib.sha256(a.tobytes()).digest() for a in target.cpu().numpy()]
    codes={v:k for k,v in enumerate(dict.fromkeys(fingerprints))}
    uid=torch.tensor([codes[v] for v in fingerprints],device="cuda")
    masks=[]
    for step,e in enumerate(ends):
        valid=cross_mask(e)
        u=uid[idx[step]]
        distinct=u[:,None]!=u[None]
        valid &= distinct|torch.eye(len(e),device="cuda",dtype=torch.bool)
        masks.append(valid)
    masks=torch.stack(masks)
    return cfg,target,idx,masks


def cross_check():
    import copy
    from .cross_background import CrossBackground
    tic=time.monotonic()
    data=cross_data()
    m=cross_model()
    init=copy.deepcopy(m.state_dict())
    groups={}
    for name,p in m.named_parameters():
        groups.setdefault(name.split(".")[0],[]).append(p)
    ids=[torch.arange(8,device="cuda")]*2
    m.zero_grad(set_to_none=True)
    loss=cross_source(m,data,ids,"R")
    loss.backward()
    grad={k:float(torch.cat([p.grad.flatten() for p in ps if p.grad is not None]).norm()) for k,ps in groups.items()}
    assert all(np.isfinite(list(grad.values()))) and grad["history"]>0 and grad["head"]>0
    opt=torch.optim.AdamW(m.parameters(),lr=1e-4)
    opt.step()
    with torch.no_grad():
        change=float((m(data["select"][0]["clean"][:8])-cross_model()(data["select"][0]["clean"][:8])).abs().max())
    assert change>0
    m.load_state_dict(init)
    cfg,target,ix=c880_target("PSM")
    plan=np.load(ROOT/"inputs/PSM/plan.npz")["u"]
    x=target[ix[0]]
    mask=cross_mask(plan[0])
    m.zero_grad(set_to_none=True)
    temporal, detail=m.temporal(x,mask,True)
    temporal.backward()
    tgrad={k:float(torch.cat([p.grad.flatten() for p in ps if p.grad is not None]).norm()) for k,ps in groups.items()
           if any(p.grad is not None for p in ps)}
    assert tgrad["history"]>0 and tgrad["history_projection"]>0 and tgrad["block_projection"]>0
    with torch.no_grad():
        zh=m.history_embedding(x[:,:64])
        zy=m.block_embedding(x[:,64:])
        # Calls expose only their declared input. Perturb the opposite block.
        altered=x.clone();altered[:,64:]+=3
        h_error=float((zh-m.history_embedding(altered[:,:64])).abs().max())
        altered=x.clone();altered[:,:64]+=3
        y_error=float((zy-m.block_embedding(altered[:,64:])).abs().max())
        assert h_error==y_error==0
        p=m(x,True)
        sum_error=float((p["contribution"].sum(-1)-p["score"]).abs().max())
        old=Live()(x).cpu().numpy()
        new=m(x).cpu().numpy()
        from scipy.stats import spearmanr
        correlation=float(spearmanr(old,new).statistic)
        assert abs(correlation)<.999
    # Check SWaT target and unequal source channel counts on real inputs.
    swcfg,sw,swix=c880_target("SWAT")
    swmask=cross_mask(np.load(ROOT/"inputs/SWAT/plan.npz")["u"][0])
    swloss=m.temporal(sw[swix[0]],swmask)
    assert torch.isfinite(swloss)
    # Time actual eager end-to-end steps with 2 source domains, no warmup mutations to formal init.
    torch.cuda.synchronize()
    start=time.monotonic()
    for _ in range(10):
        opt.zero_grad(set_to_none=True)
        ls=cross_source(m,data,ids,"R")+m.temporal(x,mask)
        ls.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1)
        opt.step()
    torch.cuda.synchronize()
    seconds=(time.monotonic()-start)/10
    params=sum(p.numel() for p in m.parameters())
    write(CROSS/"engineering.json",dict(parameters=params,groups={k:sum(p.numel() for p in ps) for k,ps in groups.items()},
          copied=m.copied,parent=m.parent_identity,source_gradient=grad,temporal_gradient=tgrad,loss=float(loss),
          time_loss=float(temporal),SWAT_time_loss=float(swloss),temporal_inputs=[h_error,y_error],negative_mask=detail,
          score_contribution_error=sum_error,old_nll_spearman=correlation,updated_score_change=change,
          eager_seconds_per_update=seconds,peak_bytes=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-tic,
          no_conditional_predictor=True,formal_initial_state_untouched=True))
    print("CHECK PASSED",params,"parameters",seconds,"seconds/update",flush=True)


def cross_train(arm,stage,task=None):
    assert arm in ("R","G") and stage in ("source","U","S")
    dst=CROSS/"models"/arm/(stage if task is None else stage+"_"+task)
    if (dst/"trained.json").exists(): return
    dst.mkdir(parents=True,exist_ok=True)
    tic=time.monotonic()
    data=cross_data()
    planpath=CROSS/("source_plan.npz" if stage=="source" else "continuation_plan.npz")
    with np.load(planpath) as z: plans=[torch.as_tensor(z[str(d)],device="cuda") for d in range(2)]
    initial=None if stage=="source" else CROSS/"models"/arm/"source/selected.pt"
    m=cross_model(initial)
    cross_save(m,dst/"initial.pt",step=0)
    opt=torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=1e-4)
    cfg=None
    if stage=="U":
        cfg,target,idx,masks=cross_target(task)
        assert len(idx)==2000
    n=960 if stage=="source" else 2000
    warm=80 if stage=="source" else 200
    rows=[]; trace=[];best=float("inf");selected=0
    def observe(step):
        nonlocal best,selected
        r=cross_evaluate(m,data,arm)
        for v in r: v["step"]=step
        rows.extend(r)
        val=sum(v["loss"] for v in r)/2
        if val<best:
            best=val;selected=step;cross_save(m,dst/"selected.pt",step=step)
        pd.DataFrame(rows).to_csv(dst/"curve.csv",index=False)
        print(arm,stage,task,"SELECT",step,val,"chosen",selected,flush=True)
    if stage=="source":observe(0)
    for step in range(n):
        lr=1e-4*min((step+1)/warm,1)
        for g in opt.param_groups:g["lr"]=lr
        opt.zero_grad(set_to_none=True)
        source=cross_source(m,data,[p[step] for p in plans],arm)
        time_loss=m.temporal(target[idx[step]],masks[step]) if stage=="U" else source*0
        loss=source+time_loss
        assert torch.isfinite(loss)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1)
        assert torch.isfinite(grad)
        opt.step()
        if step==0 or (step+1)%80==0 or step+1==n:
            torch.cuda.synchronize()
            trace.append(dict(step=step+1,source=float(source),time=float(time_loss),loss=float(loss),
                              gradient=float(grad),lr=lr,seconds=time.monotonic()-tic))
            write(dst/"progress.json",dict(arm=arm,stage=stage,task=task,trace=trace))
            print(arm,stage,task,"STEP",step+1,float(loss),"seconds",time.monotonic()-tic,flush=True)
        if stage=="source" and (step+1)%80==0:observe(step+1)
        if step+1==880 and stage=="source":cross_save(m,dst/"step880.pt",step=step+1)
    cross_save(m,dst/"final.pt",step=n)
    if stage!="source": selected=n
    metrics=cross_evaluate(m,data,arm)
    fitmetrics=cross_evaluate(m,data,arm,"fit")
    pd.DataFrame(metrics+fitmetrics).to_csv(dst/"source_metrics.csv",index=False)
    write(dst/"trained.json",dict(arm=arm,stage=stage,task=task,steps=n,selected=selected,
          parameters=sum(p.numel() for p in m.parameters()),source_plan=digest(planpath),
          pool=digest(CROSS/"pool.pt"),initial=digest(dst/"initial.pt"),final=digest(dst/"final.pt"),
          parent=m.parent_identity,source_selected=None if initial is None else digest(initial),
          target_input=cfg,trace=trace,peak_bytes=torch.cuda.max_memory_allocated(),
          seconds=time.monotonic()-tic,fresh_adam=True,target_forward=stage=="U",
          coefficients=dict(source=1,time=1 if stage=="U" else 0)))
    print("DONE",arm,stage,task,flush=True)


@torch.no_grad()
def cross_score(task,arm):
    from .target_response_run import windows
    dst=CROSS/"scores"/arm/task
    if (dst/"receipt.json").exists():return
    dst.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((ROOT/"inputs"/task/"identity.json").read_text())
    assert digest(ROOT/"inputs"/task/"numeric.npy")==cfg["numeric"]
    paths={"Z":CROSS/"models"/arm/"source/selected.pt"}
    if task in ("PSM","SWAT"):
        paths.update(U=CROSS/"models"/arm/("U_"+task)/"final.pt", S=CROSS/"models"/arm/"S/final.pt")
    models={k:cross_model(v) for k,v in paths.items()}
    raw=torch.as_tensor(np.load(ROOT/"inputs"/task/"numeric.npy"),device="cuda")
    tic=time.monotonic();scores={}
    lo=min(a for a,b in cfg["panels"].values());hi=max(b for a,b in cfg["panels"].values())
    for start in range(lo,hi,128):
        stop=min(start+128,hi)
        x=windows(raw,np.arange(start,stop)-cfg["origin"])
        for mode,m in models.items():
            panels=cfg["panels"] if mode=="Z" else {"query":cfg["panels"]["query"]}
            if not any(max(a,start)<min(b,stop) for a,b in panels.values()):continue
            out=m(x).cpu().numpy()
            assert np.isfinite(out).all()
            for panel,(a,b) in panels.items():
                if max(a,start)<min(b,stop):
                    scores.setdefault(mode+"_"+panel,[]).append(out[max(a,start)-start:min(b,stop)-start])
    arrays={k:np.concatenate(v) for k,v in scores.items()}
    p,q=cfg["panels"]["public"],cfg["panels"]["query"]
    if p[0]<=q[0] and q[1]<=p[1]:
        np.testing.assert_array_equal(arrays["Z_query"],arrays["Z_public"][q[0]-p[0]:q[1]-p[0]])
    np.savez_compressed(dst/"scores.npz",**arrays)
    write(dst/"receipt.json",dict(task=task,variant="cross_"+arm,seed=2025,input=cfg,
          parent=models["Z"].parent_identity,weights={k:digest(v) for k,v in paths.items()},
          bank=digest(dst/"scores.npz"),seconds=time.monotonic()-tic,score="single learned logit",
          peak_bytes=torch.cuda.max_memory_allocated()))
    print("SEALED",arm,task,time.monotonic()-tic,flush=True)


def cross_probe(arm,stage,task=None):
    from .anchored_probe import records
    from .operating_probe import regime
    from sklearn.metrics import roc_auc_score
    dst=CROSS/"models"/arm/(stage if task is None else stage+"_"+task)
    if (dst/"mechanism.csv").exists():return
    m=cross_model(dst/("selected.pt" if stage=="source" else "final.pt"))
    rows=[];tic=time.monotonic()
    def compare(outputs,kind,positive,negative,bank,lag,noise):
        a,b=outputs[positive],outputs[negative]
        for scope in ("system","local","contribution"):
            aa,bb=a[scope],b[scope]
            rows.append(dict(arm=arm,stage=stage,task=task or "shared",bank=bank,lag=lag,noise=noise,
                kind=kind,scope=scope,AUC=roc_auc_score(np.r_[np.zeros(len(bb)),np.ones(len(aa))],np.r_[bb,aa]),
                delta_mean=float((aa-bb).mean()),delta_median=float(np.median(aa-bb)),
                weight_positive=float(a["weight"].mean()),weight_negative=float(b["weight"].mean()),n=len(aa)))
    def observe(w,rc):
        with torch.no_grad():
            d=m(w,True)
            ids=torch.arange(len(w),device=w.device)
            return {k:v.cpu().numpy() for k,v in dict(system=d["score"],local=d["local"][ids,rc],
                    contribution=d["contribution"][ids,rc],weight=d["weight"][ids,rc]).items()}
    for bank,first,ps in (("archived",680001,721031),("resampled",848021,948031),("previous_fresh_exposed",1204064,1240192)):
        for lag in (4,8,16):
            for noise in (.04,.4):
                outs={}
                for edit in ("clean","propagated","delay","weak"):
                    w,ids=records(first,96,lag,noise,edit)
                    outs[edit]=observe(w,ids[:,4])
                compare(outs,"delay","delay","propagated",bank,lag,noise)
                compare(outs,"weak","weak","clean",bank,lag,noise)
        w,rc=regime(ps,96)
        outs={k:observe(v[:,-72:],rc) for k,v in w.items()}
        compare(outs,"violation","violation","propagated",bank,8,.1)
        compare(outs,"legal","propagated","clean",bank,8,.1)
    pd.DataFrame(rows).to_csv(dst/"mechanism.csv",index=False)
    write(dst/"mechanism_receipt.json",dict(seconds=time.monotonic()-tic,weight=digest(dst/("selected.pt" if stage=="source" else "final.pt")),
          all_banks_development_exposed=True))
    print("PROBE",arm,stage,task,flush=True)





def cross_posthoc():
    tic=time.monotonic()
    paths=sorted((CROSS/"scores").glob("*/*/receipt.json"))
    assert len(paths)==60
    for p in paths:c880_distributions(p)
    for name in ("distributions","events"):
        tables=[]
        for p in paths:
            t=pd.read_csv(p.parent/(name+".csv"))
            t["arm"]=p.parent.parent.name;tables.append(t)
        pd.concat(tables,ignore_index=True).to_csv(CROSS/(name+".csv"),index=False)
    write(CROSS/"posthoc.json",dict(seconds=time.monotonic()-tic,labels_opened_after_banks_sealed=True))
    print("POSTHOC COMPLETE",flush=True)


def cross_verify():
    import copy
    from .cross_background import CrossBackground
    tic=time.monotonic()
    base=CROSS/"models"
    initial=[torch.load(base/a/"source/initial.pt",weights_only=False,map_location="cpu") for a in ("R","G")]
    assert all(torch.equal(initial[0]["state"][k],initial[1]["state"][k]) for k in initial[0]["state"])
    data=cross_data()
    changed=[];temporal=[];negative=[]
    for arm in ("R","G"):
        source_meta=json.loads((base/arm/"source/trained.json").read_text())
        curve=pd.read_csv(base/arm/"source/curve.csv").groupby("step").loss.mean()
        assert source_meta["selected"]==int(curve.idxmin())
        for stage,task in (("source",None),("S",None),("U","PSM"),("U","SWAT")):
            dst=base/arm/(stage if task is None else stage+"_"+task)
            info=json.loads((dst/"trained.json").read_text())
            assert info["steps"]==(960 if stage=="source" else 2000)
            assert info["parameters"]==12724 and info["fresh_adam"]
            assert info["source_plan"]==digest(CROSS/("source_plan.npz" if stage=="source" else "continuation_plan.npz"))
            a=torch.load(dst/"initial.pt",weights_only=False,map_location="cpu")["state"]
            b=torch.load(dst/"final.pt",weights_only=False,map_location="cpu")["state"]
            for group in {k.split(".")[0] for k in a}:
                keys=[k for k in a if k.split(".")[0]==group]
                delta=sum((b[k]-a[k]).square().sum().item() for k in keys)**.5
                assert np.isfinite(delta)
                changed.append(dict(arm=arm,stage=stage,task=task or "shared",group=group,delta_norm=delta))
            assert all(abs(t["loss"]-t["source"]-t["time"])<1e-5 for t in info["trace"])
            if stage in ("U","S"):
                zz=torch.load(base/arm/"source/selected.pt",weights_only=False,map_location="cpu")["state"]
                assert all(torch.equal(a[k],zz[k]) for k in a)
            if stage=="S":
                assert not info["target_forward"] and info["target_input"] is None
                assert all(t["time"]==0 for t in info["trace"])
    for task in ("PSM","SWAT"):
        cfg,target,idx,masks=cross_target(task)
        valid=masks.sum(-1)>1
        negative.append(dict(task=task,steps=len(masks),mean_negatives=float((masks.sum((1,2))-16).float().mean()),
                             minimum_negatives=int((masks.sum((1,2))-16).min()),valid_rows=int(valid.sum()),total_rows=valid.numel()))
        x=target[idx[0]]
        for arm in ("R","G"):
            z=cross_model(base/arm/"source/selected.pt")
            for state,path in (("Z",base/arm/"source/selected.pt"),("S",base/arm/"S/final.pt"),("U",base/arm/("U_"+task)/"final.pt")):
                m=cross_model(path)
                with torch.no_grad():
                    losses=[float(m.temporal(target[idx[j]],masks[j])) for j in (0,1000,1999)]
                    temporal.append(dict(arm=arm,task=task,state=state,time_loss_mean=float(np.mean(losses)),sampled_plan_steps="1,1001,2000"))
            m=cross_model(base/arm/"source/selected.pt")
            m.zero_grad(set_to_none=True)
            lt=m.temporal(x,masks[0])
            lt.backward()
            before=m(x).detach()
            opt=torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=0)
            opt.step()
            after=m(x).detach()
            temporal.append(dict(arm=arm,task=task,state="time_only_counterfactual",score_max_change=float((after-before).abs().max())))
            assert float((after-before).abs().max())>0
        with torch.no_grad():
            m=cross_model(base/"R/source/selected.pt")
            together=m(x[:4])
            separate=torch.cat([m(v[None]) for v in x[:4]])
            err=float((together-separate).abs().max())
            assert err<2e-5
    pd.DataFrame(changed).to_csv(CROSS/"parameter_updates.csv",index=False)
    pd.DataFrame(temporal).to_csv(CROSS/"temporal_diagnostics.csv",index=False)
    pd.DataFrame(negative).to_csv(CROSS/"negative_audit.csv",index=False)
    # Audit actual rounded generic windows, not merely their pre-addition noise.
    energy=[]
    for role in ("fit","select"):
        for d,item in enumerate(data[role]):
            r=item["R"]-item["clean"];g=item["G"]-item["clean"]
            re=r.square().sum((1,2));ge=g.square().sum((1,2))
            energy.append(dict(role=role,source=("TEP","HAI")[d],
                               relative_energy_error_max=float(((re-ge).abs()/re.clamp_min(1e-20)).max()),
                               changed_entry_mismatch=int(((r!=0)!=(g!=0)).sum())))
    write(CROSS/"verification.json",dict(same_source_initial_state=True,
        source_selection="earliest minimum SOURCE SELECT classification loss",
        continuation_plan=digest(CROSS/"continuation_plan.npz"),batch_single_score_error=err,
        exact_generic_actual_window_audit=energy,parameters=12724,
        no_target_training_in_S=True,no_target_anomaly_labels_in_losses=True,
        conditional_predictor_not_present=True,score="single shared learned logit",
        seconds=time.monotonic()-tic))
    print("CROSS VERIFIED",flush=True)

def cross_queue(j):
    tic=time.monotonic()
    if j in (0,1):
        task=("PSM","SWAT")[j]
        for arm in ("R","G"):
            cross_train(arm,"U",task)
            cross_probe(arm,"U",task)
        # S has no target forward; only wait for its completed matching reference.
        for arm in ("R","G"):
            while not (CROSS/"models"/arm/"S/trained.json").exists():
                time.sleep(2)
            cross_score(task,arm)
    else:
        arm=("R","G")[j-2]
        cross_train(arm,"S")
        cross_probe(arm,"source")
        cross_probe(arm,"S")
        for task in [t for t in c880_tasks() if t.startswith("machine")][j-2::2]:
            for a in ("R","G"):cross_score(task,a)
    write(CROSS/("worker_"+str(j)+".json"),dict(worker=j,seconds=time.monotonic()-tic))


def cross_collect():
    # Label source-final and source-selected explicitly; public Z uses selected only.
    started=time.monotonic()
    for arm in ("R","G"):
        dst=CROSS/"models"/arm/"source"
        t=pd.read_csv(dst/"source_metrics.csv",engine="python")
        if "state" not in t:
            data=cross_data()
            t["state"]="final"
            m=cross_model(dst/"selected.pt")
            rows=cross_evaluate(m,data,arm)+cross_evaluate(m,data,arm,"fit")
            for r in rows:r["state"]="selected"
            pd.concat([t,pd.DataFrame(rows)],ignore_index=True).to_csv(dst/"source_metrics.csv",index=False)
            del data,m
            torch.cuda.empty_cache()
    from .revision_metrics import measure
    import csv
    paths=sorted((CROSS/"scores").glob("*/*/receipt.json"))
    assert len(paths)==60
    for p in paths:measure(p)
    # Preserve literal full-precision fields; avoid platform parser inference on hashes.
    def read_rows(p):
        with p.open(newline="") as f:return list(csv.DictReader(f))
    def save_rows(rows,p):
        fields=list(dict.fromkeys(k for r in rows for k in r))
        with p.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    allmetrics=[r for p in paths for r in read_rows(p.parent/"metrics.csv")]
    for r in allmetrics:
        assert all(np.isfinite(float(r[k])) for k in ("AP","ROC_AUC","VUS_PR","VUS_ROC"))
        assert float(r["check"])<1e-10
    save_rows(allmetrics,CROSS/"entity.csv")
    identities=[]
    for p in paths:
        r=json.loads(p.read_text())
        for mode,sha in r["weights"].items():
            panels=r["input"]["panels"] if mode=="Z" else {"query":r["input"]["panels"]["query"]}
            for panel,(lo,hi) in panels.items():
                identities.append(dict(arm=p.parent.parent.name,task=r["task"],mode=mode,panel=panel,
                    start=lo,stop=hi,points=hi-lo,history=64,current=8,publication="current block end",
                    input=r["input"]["numeric"],plan=r["input"]["plan"],origin=r["input"]["origin"],
                    weight=sha,score_bank=r["bank"],parent=r["parent"],score=r["score"]))
    save_rows(identities,CROSS/"identities.csv")
    manifests=[]
    for p in (CROSS/"models").glob("*/*/trained.json"):
        r=json.loads(p.read_text());manifests.append({k:v for k,v in r.items() if k not in ("trace","target_input","coefficients")})
    assert len(manifests)==8
    save_rows(manifests,CROSS/"manifest.csv")
    for name in ("mechanism","source_metrics","curve"):
        rows=[]
        for f in (CROSS/"models").glob("*/*/"+name+".csv"):
            for r in read_rows(f):
                r.update(arm=f.parent.parent.name,endpoint=f.parent.name);rows.append(r)
        if rows:save_rows(rows,CROSS/(name+".csv"))
    write(CROSS/"collection.json",dict(seconds=time.monotonic()-started,banks=len(paths),endpoints=len(manifests),rows=len(allmetrics),
          seeds=1,SMD_public=28,SMD_U=0,SMD_F=0,cost_process_hours=sum(r["seconds"] for r in manifests)/3600
          +sum(json.loads(p.read_text())["seconds"] for p in paths)/3600))
    print("COLLECTED",len(allmetrics),flush=True)



# Frozen representation readout diagnostic; never a deployed method branch.
READABILITY = CROSS / "readability"


@torch.no_grad()
def readability_extract():
    """Export R's uncompressed variable features; only diagnostic A gets edit identity."""
    import hashlib
    import gc
    READABILITY.mkdir(parents=True, exist_ok=True)
    source_paths = {a: CROSS / "models" / a / "source/selected.pt" for a in ("R", "G")}
    identities = {a: digest(p) for a, p in source_paths.items()}
    identities["pool"] = digest(CROSS / "pool.pt")
    prepared = json.loads((CROSS / "prepared.json").read_text())
    assert identities["pool"] == prepared["pool"]
    if (READABILITY / "extraction.json").exists():
        old = json.loads((READABILITY / "extraction.json").read_text())
        assert old["identities"] == identities
        assert digest(READABILITY / "features.pt") == old["features"]
        return
    tic = time.monotonic()
    models = {a: cross_model(p).eval().requires_grad_(False) for a, p in source_paths.items()}
    teacher = Live().eval().requires_grad_(False)
    assert teacher.identity == models["R"].parent_identity
    for a, step in (("R", 880), ("G", 960)):
        assert torch.load(source_paths[a], weights_only=False)["step"] == step
    data = cross_data()
    output = {}
    audits = []
    decompositions = []
    errors = []
    from scipy.stats import rankdata
    for role in ("fit", "select"):
        output[role] = []
        for domain, item in zip(("TEP", "HAI"), data[role]):
            change = (item["preserve"] - item["R"]).abs().sum(1)
            assert ((change > 1e-8).sum(-1) == 1).all()
            receiver = change.argmax(-1)
            n = len(receiver)
            current = dict(receiver=receiver.cpu(), original_ids=item["original_ids"].cpu(), views={})
            current["background"] = [
                hashlib.sha256(v.tobytes()).hexdigest()
                for v in item["clean"].cpu().numpy()
            ]
            senders, gains, preserve_error, disrupt_error = [], [], [], []
            for start in range(0, n, 64):
                stop = min(start + 64, n)
                x = item["clean"][start:stop]
                _, _, _, raw = teacher(x, True)
                rc = receiver[start:stop]
                ii = torch.arange(stop-start, device="cuda")
                sender = raw[2][ii, rc]
                gain = raw[3][ii, rc]
                senders.append(sender.cpu())
                gains.append(gain.cpu())
                assert (sender != rc).all()
                for view, dst in (("preserve", preserve_error), ("R", disrupt_error)):
                    delta = (item[view][start:stop] - x)[:, 64:]
                    innovation = delta - raw[3][:, None] * F.pad(
                        delta[:, :4].gather(-1, raw[2][:, None].expand(-1, 4, -1)),
                        (0, 0, 4, 0))
                    dst.append(innovation[ii, :, rc].cpu())
            current["sender"] = torch.cat(senders)
            current["gain"] = torch.cat(gains)
            ep, ed = torch.cat(preserve_error), torch.cat(disrupt_error)
            # Errors include only float32 addition/rounding in the cached edits.
            max_error = float(ep.abs().max())
            broken = ed.square().sum(-1)
            assert max_error < 5e-5 and (broken > 1e-10).all()
            audits.append(dict(role=role, source=domain, n=n,
                preserve_innovation_max=max_error,
                disrupt_innovation_energy_median=float(broken.median()),
                teacher_gain_abs_median=float(current["gain"].abs().median()),
                duplicate_clean_windows=n-len(set(current["background"])),
                receiver_from_unique_difference=True,
                current_teacher_coefficients_from72=True))
            for view in ("clean", "preserve", "R", "G"):
                records = {k: [] for k in ("feature", "local", "weight", "contribution", "pooled", "score", "G_score", "parent_score")}
                for start in range(0, n, 64):
                    x = item[view][start:start+64]
                    values = models["R"](x, True)
                    pooled = (values["weight"][..., None] * values["feature"]).sum(1)
                    err = float((values["contribution"].sum(-1) - values["score"]).abs().max())
                    err2 = float((models["R"].head(pooled).squeeze(-1)-values["score"]).abs().max())
                    errors.append((err, err2))
                    values["pooled"] = pooled
                    for k in ("feature", "local", "weight", "contribution", "pooled", "score"):
                        records[k].append(values[k].cpu())
                    records["G_score"].append(models["G"](x).cpu())
                    records["parent_score"].append(teacher(x).cpu())
                current["views"][view] = {k: torch.cat(v) for k, v in records.items()}
            pr, di = (current["views"][v] for v in ("preserve", "R"))
            ix = torch.arange(n)
            rc = current["receiver"]
            measures = dict(
                receiver_local_difference=di["local"][ix, rc]-pr["local"][ix, rc],
                receiver_pool_weight_difference=di["weight"][ix, rc]-pr["weight"][ix, rc],
                receiver_contribution_difference=di["contribution"][ix, rc]-pr["contribution"][ix, rc],
                system_score_difference=di["score"]-pr["score"],
                preserve_receiver_weight=pr["weight"][ix, rc],
                disrupt_receiver_weight=di["weight"][ix, rc],
                preserve_receiver_contribution=pr["contribution"][ix, rc],
                disrupt_receiver_contribution=di["contribution"][ix, rc],
            )
            measures["other_variables_contribution_difference"] = (
                measures["system_score_difference"]-measures["receiver_contribution_difference"])
            for name, v in (("preserve", pr), ("disrupt", di)):
                rank = torch.from_numpy(np.stack([rankdata(-a, method="average") for a in v["contribution"].numpy()]))
                measures[name+"_receiver_contribution_rank"] = rank[ix, rc].float()
                measures[name+"_other_contribution"] = v["score"]-v["contribution"][ix, rc]
            for name, val in measures.items():
                z = val.numpy()
                decompositions.append(dict(source=domain, role=role, measure=name, n=n,
                    mean=float(z.mean()), median=float(np.median(z)),
                    q05=float(np.quantile(z, .05)), q95=float(np.quantile(z, .95))))
            output[role].append(current)
    assert max(x[0] for x in errors) == 0
    assert max(x[1] for x in errors) < 2e-5
    torch.save(output, READABILITY / "features.pt")
    pd.DataFrame(decompositions).to_csv(READABILITY / "decomposition.csv", index=False)
    pd.DataFrame(audits).to_csv(READABILITY / "teacher_audit.csv", index=False)
    write(READABILITY / "extraction.json", dict(identities=identities,
        parent=teacher.identity, features=digest(READABILITY / "features.pt"),
        maximum_contribution_sum_error=max(x[0] for x in errors),
        maximum_head_pooled_error=max(x[1] for x in errors),
        R_frozen_parameters=sum(p.numel() for p in models["R"].parameters()),
        all_R_parameters_frozen=not any(p.requires_grad for p in models["R"].parameters()),
        seconds=time.monotonic()-tic, peak_bytes=torch.cuda.max_memory_allocated(),
        source_only=True, no_public_or_query_forward=True))
    print("Frozen source features and original contributions exported", flush=True)
    del models, teacher, data
    gc.collect()
    torch.cuda.empty_cache()


class ReadabilityHead(nn.Module):
    """One identical 833-parameter MLP, with only C's fixed symmetric reduction."""
    def __init__(self, kind):
        super().__init__()
        assert kind in ("A", "B", "C")
        self.kind = kind
        self.net = nn.Sequential(nn.Linear(24, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x):
        local = self.net(x).squeeze(-1)
        if self.kind == "C":
            return torch.logsumexp(local, -1) - np.log(x.size(1))
        return local


def readability_inputs(item, view, kind, mean, scale):
    r = item["views"][view]
    if kind == "A":
        x = r["feature"][torch.arange(len(item["receiver"])), item["receiver"]]
    elif kind == "B":
        x = r["pooled"]
    else:
        x = r["feature"]
    return ((x - mean) / scale).cuda()


def readability_fit():
    if (READABILITY / "fit.json").exists():
        return
    tic = time.monotonic()
    cache = torch.load(READABILITY / "features.pt", weights_only=False)
    pieces = [a["views"][v]["feature"] for a in cache["fit"] for v in ("preserve", "R")]
    mean = sum(x.mean((0, 1)) for x in pieces) / 4
    variance = sum(x.square().mean((0, 1)) for x in pieces) / 4 - mean.square()
    scale = (variance.clamp_min(0) + 1e-6).sqrt()
    torch.save(dict(mean=mean, scale=scale), READABILITY / "normalizer.pt")
    rng = np.random.default_rng(640205)
    plan = [rng.integers(len(item["receiver"]), size=(2000, 32)) for item in cache["fit"]]
    np.savez_compressed(READABILITY / "fit_plan.npz", **{str(i): a for i, a in enumerate(plan)})
    rows = []
    init_states = []
    updates = []
    for kind in ("A", "B", "C"):
        inputs = [{v: readability_inputs(item, v, kind, mean, scale) for v in ("preserve", "R")} for item in cache["fit"]]
        torch.manual_seed(2025)
        head = ReadabilityHead(kind).cuda()
        initial = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        init_states.append(initial)
        assert sum(p.numel() for p in head.parameters()) == 833
        opt = torch.optim.AdamW(head.parameters(), lr=.003, weight_decay=0)
        assert sum(p.numel() for g in opt.param_groups for p in g["params"]) == 833
        for step in range(2000):
            opt.zero_grad(set_to_none=True)
            loss = 0
            for d in range(2):
                ids = torch.as_tensor(plan[d][step], device="cuda")
                x = torch.cat((inputs[d]["preserve"][ids], inputs[d]["R"][ids]))
                score = head(x)
                loss = loss + .5 * (F.softplus(score[:32]).mean() + F.softplus(-score[32:]).mean())
            assert torch.isfinite(loss)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(head.parameters(), 1)
            assert torch.isfinite(grad)
            opt.step()
            if step == 0 or (step+1) % 200 == 0:
                rows.append(dict(head=kind, step=step+1, FIT_batch_loss=float(loss.detach()), gradient=float(grad)))
        torch.save(dict(state=head.state_dict(), kind=kind, parameters=833, steps=2000),
                   READABILITY / ("head_"+kind+".pt"))
        change = sum((v.cpu()-initial[k]).square().sum().item() for k,v in head.state_dict().items())**.5
        updates.append(dict(head=kind, parameter_displacement=change))
        assert change > 0
        del inputs, head, opt
        torch.cuda.empty_cache()
    assert all(torch.equal(init_states[0][k], s[k]) for s in init_states[1:] for k in s)
    pd.DataFrame(rows).to_csv(READABILITY / "fit_curve.csv", index=False)
    write(READABILITY / "fit.json", dict(parameters_per_head=833, steps=2000,
        shared_initial_state=True, optimizer="fresh AdamW lr.003 wd0 clip1 no warmup",
        source_plan=digest(READABILITY / "fit_plan.npz"),
        features=digest(READABILITY / "features.pt"), normalizer=digest(READABILITY / "normalizer.pt"),
        normalizer_roles=["fit"], selected_step=2000, SELECT_used_for_fitting=False,
        frozen_cache_has_gradient=False, updates=updates, seconds=time.monotonic()-tic))
    print("Three fixed heads fitted without SELECT", flush=True)


def readability_statistics(preserve, disrupt, backgrounds):
    from sklearn.metrics import roc_auc_score
    pr, di = np.asarray(preserve), np.asarray(disrupt)
    n = len(pr)
    auc = float(roc_auc_score(np.r_[np.zeros(n), np.ones(n)], np.r_[pr, di]))
    same_credit = 0.
    same_count = 0
    groups = {}
    for i, key in enumerate(backgrounds):
        groups.setdefault(key, []).append(i)
    for ids in groups.values():
        a, b = di[ids, None], pr[None, ids]
        same_credit += float(((a > b) + .5 * (a == b)).sum())
        same_count += len(ids)**2
    cross = (auc*n*n-same_credit)/(n*n-same_count) if n*n > same_count else np.nan
    diff = di-pr
    return dict(n_pairs=n, unique_backgrounds=len(groups), AUC=auc,
        cross_background_AUC=cross, cross_background_comparisons=n*n-same_count,
        paired_win=float((diff>0).mean()), paired_tie=float((diff==0).mean()),
        difference_mean=float(diff.mean()), difference_median=float(np.median(diff)),
        difference_q05=float(np.quantile(diff,.05)), difference_q95=float(np.quantile(diff,.95)))


@torch.no_grad()
def readability_evaluate():
    if (READABILITY / "evaluation.json").exists():
        receipt = json.loads((READABILITY / "evaluation.json").read_text())
        assert all(digest(READABILITY / ("head_"+k+".pt")) == sha
                   for k,sha in receipt["head_checkpoints"].items())
        assert digest(READABILITY/"diagnostic_scores.pt") == receipt["scores"]
        print("Reused sealed diagnostic scores; SELECT not reopened",flush=True)
        return
    tic = time.monotonic()
    cache = torch.load(READABILITY / "features.pt", weights_only=False)
    norm = torch.load(READABILITY / "normalizer.pt", weights_only=False)
    heads = {}
    for kind in ("A","B","C"):
        d = torch.load(READABILITY / ("head_"+kind+".pt"), weights_only=False)
        h = ReadabilityHead(kind).cuda()
        h.load_state_dict(d["state"])
        heads[kind] = h.eval().requires_grad_(False)
    rows, distributions = [], []
    sealed = {}
    identity_errors = []
    for role in ("fit", "select"):
        sealed[role] = []
        for source, item in zip(("TEP","HAI"), cache[role]):
            n = len(item["receiver"])
            methods = {}
            for view, values in item["views"].items():
                ii = torch.arange(n)
                methods.setdefault("R_original_local_known", {})[view] = values["local"][ii,item["receiver"]].numpy()
                methods.setdefault("R_original_system", {})[view] = values["score"].numpy()
                methods.setdefault("G_archived_system", {})[view] = values["G_score"].numpy()
                methods.setdefault("parent4c_NLL_system", {})[view] = values["parent_score"].numpy()
            for kind, head in heads.items():
                for view in ("clean","preserve","R","G"):
                    x = readability_inputs(item,view,kind,norm["mean"],norm["scale"])
                    score = torch.cat([head(x[j:j+128]) for j in range(0,n,128)]).cpu().numpy()
                    methods.setdefault(kind,{})[view] = score
                if kind in ("B","C"):
                    modified = {**item, "receiver": torch.roll(item["receiver"],1)}
                    alt = readability_inputs(modified,"preserve",kind,norm["mean"],norm["scale"])
                    original = readability_inputs(item,"preserve",kind,norm["mean"],norm["scale"])
                    error = float((alt-original).abs().max())
                    identity_errors.append(error)
                    assert error == 0
            for name, sc in methods.items():
                known = name in ("A","R_original_local_known")
                rows.append(dict(source=source,role=role,readout=name,
                    location="known receiver; diagnostic only" if known else "unknown receiver",
                    parameters=833 if name in heads else np.nan,
                    **readability_statistics(sc["preserve"],sc["R"],item["background"])))
                for view, val in sc.items():
                    distributions.append(dict(source=source,role=role,readout=name,
                        view={"R":"disrupt","G":"ordinary"}.get(view,view),n=len(val),
                        **dose_quantiles(val)))
            sealed[role].append(dict(scores=methods, original_ids=item["original_ids"],
                                     background=item["background"]))
    # Numerical scores are sealed before interpretation; they do not change source heads.
    torch.save(sealed, READABILITY / "diagnostic_scores.pt")
    pd.DataFrame(rows).to_csv(READABILITY / "comparison.csv", index=False)
    pd.DataFrame(distributions).to_csv(READABILITY / "distributions.csv", index=False)
    write(READABILITY / "evaluation.json", dict(one_final_evaluation=True,
        head_checkpoints={k:digest(READABILITY/("head_"+k+".pt")) for k in heads},
        scores=digest(READABILITY/"diagnostic_scores.pt"),receiver_identity_input_error=max(identity_errors),
        source_only=True,seconds=time.monotonic()-tic,SELECT_has_historical_representation_selection_exposure=True))
    print("Frozen readout FIT/SELECT evaluation completed", flush=True)



def readability_control():
    """Optional predeclared A-only fitting control; never evaluated on SELECT."""
    if (READABILITY/"optimization_control.json").exists():
        return
    tic=time.monotonic()
    cache=torch.load(READABILITY/"features.pt",weights_only=False)
    norm=torch.load(READABILITY/"normalizer.pt",weights_only=False)
    plan=np.load(READABILITY/"fit_plan.npz")
    inputs=[]; backgrounds=[]
    for d,item in enumerate(cache["fit"]):
        ids=torch.as_tensor(plan[str(d)][0,:16])
        inputs.append({v:readability_inputs(item,v,"A",norm["mean"],norm["scale"])[ids.cuda()]
                       for v in ("preserve","R")})
        backgrounds.append([item["background"][i] for i in ids.tolist()])
    torch.manual_seed(2025)
    head=ReadabilityHead("A").cuda()
    opt=torch.optim.AdamW(head.parameters(),lr=.003,weight_decay=0)
    for step in range(2000):
        opt.zero_grad(set_to_none=True)
        loss=0
        for item in inputs:
            a,b=head(item["preserve"]),head(item["R"])
            loss=loss+.5*(F.softplus(a).mean()+F.softplus(-b).mean())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),1,error_if_nonfinite=True)
        opt.step()
    rows=[]
    with torch.no_grad():
        for d,(source,item) in enumerate(zip(("TEP","HAI"),inputs)):
            a,b=(head(item[v]).cpu().numpy() for v in ("preserve","R"))
            rows.append(dict(source=source,scope="same FIT examples only; optimization control",
                 readout="A",steps=2000,classification_loss=float(np.logaddexp(0,a).mean()+np.logaddexp(0,-b).mean()),
                 **readability_statistics(a,b,backgrounds[d])))
    pd.DataFrame(rows).to_csv(READABILITY/"optimization_control.csv",index=False)
    torch.save(head.state_dict(),READABILITY/"optimization_control.pt")
    write(READABILITY/"optimization_control.json",dict(seconds=time.monotonic()-tic,
         only_FIT_same_examples=True,parameters=833,steps=2000,same_optimizer=True,
         indices="first16 entries of each source in first fixed FIT batch",
         no_refit_of_A_B_C=True,SELECT_never_evaluated=True))
    print("A-only small-sample optimization control completed",flush=True)


def readability_feature_audit():
    cache=torch.load(READABILITY/"features.pt",weights_only=False)
    rows=[]
    for d,source in enumerate(("TEP","HAI")):
        fit_backgrounds=set(cache["fit"][d]["background"])
        for role in ("fit","select"):
            item=cache[role][d]
            ii=torch.arange(len(item["receiver"]));rc=item["receiver"]
            a,b=(item["views"][v]["feature"][ii,rc] for v in ("preserve","R"))
            local=(a-b).norm(dim=-1)
            pooled=(item["views"]["preserve"]["pooled"]-item["views"]["R"]["pooled"]).norm(dim=-1)
            rows.append(dict(source=source,role=role,n=len(ii),
                local_feature_difference_median=float(local.median()),
                local_feature_difference_q95=float(torch.quantile(local,.95)),
                pooled_feature_difference_median=float(pooled.median()),
                exact_same_receiver_features=int((local==0).sum()),
                exact_same_pooled_features=int((pooled==0).sum()),
                clean_content_seen_in_FIT=sum(b in fit_backgrounds for b in item["background"]) if role=="select" else np.nan,
                clean_unique_intersection_with_FIT=len(set(item["background"])&fit_backgrounds) if role=="select" else np.nan))
    pd.DataFrame(rows).to_csv(READABILITY/"feature_audit.csv",index=False)
    print("Feature and duplicate-background audit completed",flush=True)

def readability_run():
    readability_extract()
    readability_fit()
    readability_evaluate()


# Frozen complete-parent innovation correlation experiment, rank two only.
CORR = Path("results/innovation_correlation")


def correlation_model(path=None):
    from .innovation_correlation import InnovationCorrelation
    torch.manual_seed(2025)
    m = InnovationCorrelation(Live()).cuda()
    if path is not None:
        d = torch.load(path,weights_only=False,map_location="cuda")
        assert d["parent"] == m.identity
        m.mapping.load_state_dict(d["mapping"])
    return m


def correlation_save(m,path,step):
    path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(mapping=m.mapping.state_dict(),parent=m.identity,step=step),path)


def correlation_plan():
    from .joint_fit import cycles
    CORR.mkdir(parents=True,exist_ok=True)
    if (CORR/"plan.json").exists():return
    groups=normal_groups("source")
    meta=[]
    for d in range(2):
        fit,select=groups["fit"][d],groups["select"][d]
        stream,seen,ncells=cycles(fit,np.random.default_rng(2025+1009*d))
        train=np.array([next(stream) for _ in range(1920*32)]).reshape(1920,32,2)
        stream,seen2,ncells2=cycles(fit,np.random.default_rng(93017+1009*d))
        replay=np.array([next(stream) for _ in range(2000*8)]).reshape(2000,8,2)
        rng=np.random.default_rng(88201+d)
        valid=np.array([(i,int(rng.integers(lo,min(lo+256,len(r)-71))))
                        for i,r in enumerate(select) for lo in range(0,len(r)-71,256)])
        diag={}
        for role,recs in (("fit",fit),("select",select)):
            for half in (0,1):
                diag[role+str(half)]=np.array([(i,a) for i,r in enumerate(recs)
                    for lo,hi in [(0,len(r)//2) if half==0 else (len(r)//2,len(r))]
                    for a in range(lo,hi-71,72)],dtype=np.int64).reshape(-1,2)
        fk=np.array(sorted(set(map(tuple,np.concatenate((train.reshape(-1,2),replay.reshape(-1,2),diag["fit0"],diag["fit1"]))))),dtype=np.int64)
        sk=np.array(sorted(set(map(tuple,np.concatenate((valid,diag["select0"],diag["select1"]))))),dtype=np.int64)
        lookup={role:{tuple(p):j for j,p in enumerate(keys)} for role,keys in (("fit",fk),("select",sk))}
        def ids(a,role):
            return np.array([lookup[role][tuple(p)] for p in a.reshape(-1,2)],dtype=np.int64).reshape(a.shape[:-1])
        arrays=dict(fit_keys=fk,select_keys=sk,train=ids(train,"fit"),replay=ids(replay,"fit"),select=ids(valid,"select"))
        arrays.update({k:ids(a,"fit" if k.startswith("fit") else "select") for k,a in diag.items()})
        for role,keys,recs in (("fit",fk,fit),("select",sk,select)):
            assert all(0<=a and a+72<=len(recs[i]) for i,a in keys)
        np.savez_compressed(CORR/("plan_"+str(d)+".npz"),**arrays)
        meta.append(dict(source=("TEP","HAI")[d],fit_records=len(fit),select_records=len(select),
            legal_fit_starts=sum(len(r)-71 for r in fit),legal_select_starts=sum(len(r)-71 for r in select),
            fit_strata=ncells,visited_fit_strata=len(seen),replay_strata=len(seen2),select_windows=len(valid),
            fit_unique=len(fk),select_unique=len(sk),plan=digest(CORR/("plan_"+str(d)+".npz"))))
        assert len(seen)==ncells and len(seen2)==ncells2
    write(CORR/"plan.json",dict(seed=2025,domains=meta,no_teacher_filter=True,
        source_steps=1920,source_per_domain=32,replay_per_domain=8,U_steps=2000,
        source_optimizer=dict(lr=.001,wd=.0001,clip=1,warmup=0),
        continuation_optimizer=dict(lr=.0001,wd=.0001,clip=1,warmup=200)))
    print("Full normal-role plans frozen",meta,flush=True)


@torch.no_grad()
def correlation_cache(d):
    CORR.mkdir(parents=True,exist_ok=True)
    path=CORR/("source_"+str(d)+".pt")
    if path.exists():return
    tic=time.monotonic()
    model=correlation_model()
    groups=normal_groups("source")
    plan=np.load(CORR/("plan_"+str(d)+".npz"))
    output={}
    for role in ("fit","select"):
        parts={}
        for j in range(0,len(plan[role+"_keys"]),128):
            keys=plan[role+"_keys"][j:j+128]
            x=torch.tensor(np.stack([groups[role][d][i][a:a+72] for i,a in keys]),device="cuda",dtype=torch.float32)
            pack=model.pack(x,True)
            keep=("context","z","tau","q","ld","prior","dims","parent_score","residual")
            for key in keep:parts.setdefault(key,[]).append(pack[key].cpu())
        output[role]={k:torch.cat(v) for k,v in parts.items()}
        print("CACHED source",d,role,len(plan[role+"_keys"]),flush=True)
    torch.save(output,path)
    write(CORR/("source_"+str(d)+".json"),dict(source=("TEP","HAI")[d],parent=model.identity,
          cache=digest(path),plan=digest(CORR/("plan_"+str(d)+".npz")),seconds=time.monotonic()-tic,
          peak_bytes=torch.cuda.max_memory_allocated(),all_parent_parameters_frozen=True))
    print("NORMAL CACHE DONE",d,flush=True)


@torch.no_grad()
def correlation_target_cache(task):
    dst=CORR/"targets"/task
    if (dst/"cache.json").exists():return
    dst.mkdir(parents=True,exist_ok=True)
    tic=time.monotonic()
    cfg,target,ids=c880_target(task)
    model=correlation_model()
    values={}
    for j in range(0,len(target),128):
        pack=model.pack(target[j:j+128])
        for k,v in pack.items():values.setdefault(k,[]).append(v.cpu())
    torch.save({k:torch.cat(v) for k,v in values.items()},dst/"pack.pt")
    np.save(dst/"indices.npy",ids.cpu().numpy())
    write(dst/"cache.json",dict(task=task,input=cfg,parent=model.identity,cache=digest(dst/"pack.pt"),
          index=digest(dst/"indices.npy"),seconds=time.monotonic()-tic,unique_windows=len(target)))
    print("TARGET CACHE",task,flush=True)


def correlation_check():
    from .train import batches
    from .innovation_correlation import covariance_correlation
    import copy,math
    CORR.mkdir(parents=True,exist_ok=True)
    tic=time.monotonic()
    m=correlation_model()
    examples=list(batches(normal_groups("source")["select"],np.random.default_rng(982015),4))
    rows=[]
    for domain,x in zip(("TEP","HAI"),examples):
        p=m.pack(x,True)
        q=m.score(p,"off")
        parent=m.parent(x)
        err=float((q-parent).abs().max())
        torch.testing.assert_close(q,parent.double(),atol=3e-5,rtol=1e-5)
        # Only current observations change; every law parameter stays identical.
        alt=x.clone();alt[:,64:,0]+=7
        other=m.pack(alt,True)
        for key in ("context","precision","sender","gain","reference","normal_level","location","tau","prior"):
            torch.testing.assert_close(p[key],other[key],atol=0,rtol=0)
        torch.testing.assert_close(p["mean"][:,0],other["mean"][:,0],atol=3e-5,rtol=1e-5)
        shifted=x.clone();shifted[:,:64,0]+=4
        s=m.pack(shifted,True)
        b1=m.loadings(p["context"]);b2=m.loadings(s["context"])
        new_shift=float((b1-b2).abs().max())
        assert new_shift<2e-5
        level_error=float((p["normal_level"][:,0]-s["normal_level"][:,0]).abs().max())
        assert level_error<2e-4
        rows.append(dict(source=domain,zero_parent_error=err,protected_level_shift_error=level_error,
            own_mean_shift_error=float((p["mean"][:,0]-s["mean"][:,0]).abs().max()),
            own_precision_shift_error=float((p["precision"][:,0]-s["precision"][:,0]).abs().max()),
            new_loading_shift_error=new_shift,
            joint_NLL_shift=float((m.score(p)-m.score(s)).mean())))
    dense_errors=[]
    for c in (1,3):
        xx=examples[0][:2,:,:c]
        p=m.pack(xx,True)
        b=torch.randn(2,c,8,2,device="cuda",dtype=torch.float64)*.4
        k,t,q=covariance_correlation(b)
        dense_eig=float(torch.linalg.eigvalsh(k).min())
        assert dense_eig>0
        block=k.reshape(2,c,8,c,8)
        blockerr=max(float((block[:,j,:,j]-torch.eye(8,device="cuda")).abs().max()) for j in range(c))
        assert blockerr<1e-12
        z=p["z"][:,None].double()*p["tau"].mT.double().sqrt()[...,None]
        delta,ld,_=m.correction(z,b)
        directE=torch.einsum("bki,bij,bkj->bk",z.flatten(2),torch.linalg.inv(k),z.flatten(2))
        energyerr=float(((delta+z.square().sum((-1,-2)))-directE).abs().max())
        assert torch.allclose(delta+z.square().sum((-1,-2)),directE,atol=1e-6,rtol=1e-9)
        assert torch.allclose(ld,torch.linalg.slogdet(k).logabsdet,atol=1e-12,rtol=1e-9)
        # Build actual per-mode physical covariance from chosen precision factor.
        baseinv=torch.linalg.inv(p["factor"].double().mT)
        covariances=[]
        marginalerr=0.
        for mode in range(2):
            factor=baseinv / p["tau"][:,:,mode].double().sqrt()[...,None,None]
            l=torch.stack([torch.block_diag(*f) for f in factor])
            cov=l@k@l.mT
            covariances.append(cov)
            for j in range(c):
                expected=factor[:,j]@factor[:,j].mT
                marginalerr=max(marginalerr,float((cov[:,8*j:8*j+8,8*j:8*j+8]-expected).abs().max()))
        cov=torch.stack(covariances,1)
        rr=p["residual"].flatten(1).double()
        logp=torch.distributions.MultivariateNormal(torch.zeros_like(rr)[:,None],covariance_matrix=cov).log_prob(rr[:,None])
        exact=-torch.logsumexp(p["prior"].double()+logp,-1)/(8*c)
        fast=-torch.logsumexp(p["prior"].double()-.5*(p["q"].double()+delta-p["ld"].double()+ld[:,None]+8*c*math.log(2*math.pi)),-1)/(8*c)
        torch.testing.assert_close(fast,exact,atol=3e-5,rtol=2e-5)
        if c==1:
            assert (k-torch.eye(8,device="cuda")).abs().max()<1e-12
            torch.testing.assert_close(fast,p["parent_score"].double(),atol=3e-5,rtol=1e-5)
        # Also test the real score() path (including its exact casting order),
        # with the selected mapping when present, rather than only a manual formula.
        selected_path=CORR/"models/source/selected.pt"
        actual=correlation_model(selected_path) if selected_path.exists() else m
        mapped=actual.loadings(p["context"])
        km,_,_=covariance_correlation(mapped)
        real_cov=[]
        for mode in range(2):
            factor=baseinv/p["tau"][:,:,mode].double().sqrt()[...,None,None]
            l=torch.stack([torch.block_diag(*f) for f in factor])
            real_cov.append(l@km@l.mT)
        real_logp=torch.distributions.MultivariateNormal(torch.zeros_like(rr)[:,None],
            covariance_matrix=torch.stack(real_cov,1)).log_prob(rr[:,None])
        real_dense=-torch.logsumexp(p["prior"].double()+real_logp,-1)/(8*c)
        real_score=actual.score(p)
        torch.testing.assert_close(real_score,real_dense,atol=3e-5,rtol=2e-5)
        dense_errors.append(dict(C=c,min_eigen=dense_eig,K_block_error=blockerr,
            physical_marginal_error=marginalerr,energy_error=energyerr,NLL_error=float((fast-exact).abs().max()),
            actual_mapping="selected" if selected_path.exists() else "initial",
            actual_score_dense_error=float((real_score-real_dense).abs().max())))
    p=m.pack(examples[0])
    opt=torch.optim.AdamW(m.mapping.parameters(),lr=.001,weight_decay=.0001)
    before=m.score(p).detach()
    old=copy.deepcopy(m.mapping.state_dict())
    weights=list(m.mapping.parameters())
    cached_grad=torch.autograd.grad(m.score(p).mean(),weights)
    direct_grad=torch.autograd.grad(m(examples[0]).mean(),weights)
    gradient_error=max(float((a-b).abs().max()) for a,b in zip(cached_grad,direct_grad))
    assert gradient_error<1e-8
    before_K=covariance_correlation(m.loadings(p["context"][:1]))[0].detach()
    m.score(p).mean().backward()
    grad=float(torch.nn.utils.clip_grad_norm_(m.mapping.parameters(),1))
    assert grad>0 and np.isfinite(grad)
    opt.step()
    change=float((m.score(p)-before).abs().max())
    K_change=float((covariance_correlation(m.loadings(p["context"][:1]))[0]-before_K).abs().max())
    assert change>0 and K_change>0
    m.mapping.load_state_dict(old)
    # Exact all-zero loading is a separate counterfactual, not actual init.
    with torch.no_grad():
        zeros=copy.deepcopy(m.mapping.state_dict())
        m.mapping[-1].weight.zero_();m.mapping[-1].bias.zero_()
        zero_error=float((m.score(p)-p["parent_score"]).abs().max())
        m.mapping.load_state_dict(zeros)
    assert not any(p.requires_grad for p in m.parent.parameters())
    write(CORR/"check.json",dict(parent=m.identity,normal_checks=rows,dense=dense_errors,
        parameters=sum(p.numel() for p in m.mapping.parameters()),parent_parameters=sum(p.numel() for p in m.parent.parameters()),
        initial_gradient=grad,actual_score_update=change,K_actual_update=K_change,
        direct_cached_gradient_error=gradient_error,zero_map_error=zero_error,
        actual_init_is_not_zero=True,all_parent_frozen=True,seconds=time.monotonic()-tic))
    print("CORRELATION CHECK PASSED",dense_errors,flush=True)


def correlation_load_source():
    data=[torch.load(CORR/("source_"+str(d)+".pt"),weights_only=False) for d in range(2)]
    for item in data:
        for role in ("fit","select"):
            item[role]={k:v.cuda() for k,v in item[role].items() if k!="residual"}
    plans=[np.load(CORR/("plan_"+str(d)+".npz")) for d in range(2)]
    return data,plans


def correlation_take(pack,ids):
    return {k:v[ids] for k,v in pack.items()}


@torch.no_grad()
def correlation_validation(m,data,plans):
    rows=[]
    for d in range(2):
        ids=plans[d]["select"]
        vals=[]
        for j in range(0,len(ids),128):
            p=correlation_take(data[d]["select"],ids[j:j+128])
            vals.append(m.score(p))
        rows.append(float(torch.cat(vals).mean()))
    return rows


def correlation_train(stage,task=None):
    assert stage in ("source","U","S")
    dst=CORR/"models"/(stage if task is None else stage+"_"+task)
    if (dst/"receipt.json").exists():return
    dst.mkdir(parents=True,exist_ok=True)
    tic=time.monotonic()
    data,plans=correlation_load_source()
    init=None if stage=="source" else CORR/"models/source/selected.pt"
    m=correlation_model(init)
    correlation_save(m,dst/"initial.pt",0)
    opt=torch.optim.AdamW(m.mapping.parameters(),lr=.001 if stage=="source" else .0001,weight_decay=.0001)
    assert sum(p.numel() for g in opt.param_groups for p in g["params"])==2096
    assert not any(p.requires_grad for p in m.parent.parameters())
    if stage=="U":
        target=torch.load(CORR/"targets"/task/"pack.pt",weights_only=False)
        target={k:v.cuda() for k,v in target.items()}
        tid=np.load(CORR/"targets"/task/"indices.npy")
    n=1920 if stage=="source" else 2000
    best=float("inf");selected=0;curve=[];trace=[]
    def observe(step):
        nonlocal best,selected
        v=correlation_validation(m,data,plans)
        curve.append(dict(step=step,TEP=v[0],HAI=v[1],balanced=np.mean(v)))
        if np.mean(v)<best:
            best=float(np.mean(v));selected=step;correlation_save(m,dst/"selected.pt",step)
        pd.DataFrame(curve).to_csv(dst/"curve.csv",index=False)
        print(stage,task,"SELECT",step,v,"selected",selected,flush=True)
    if stage=="source":observe(0)
    for step in range(n):
        rate=.001 if stage=="source" else .0001*min((step+1)/200,1)
        for g in opt.param_groups:g["lr"]=rate
        opt.zero_grad(set_to_none=True)
        source=sum(m.score(correlation_take(data[d]["fit"],plans[d]["train" if stage=="source" else "replay"][step])).mean()*.5 for d in range(2))
        nt=m.score(correlation_take(target,tid[step])).mean() if stage=="U" else source*0
        loss=source+nt
        assert torch.isfinite(loss)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(m.mapping.parameters(),1,error_if_nonfinite=True)
        opt.step()
        if step==0 or (step+1)%80==0:
            trace.append(dict(step=step+1,source=float(source.detach()),target=float(nt.detach()),loss=float(loss.detach()),
                              gradient=float(grad),lr=rate,seconds=time.monotonic()-tic))
            write(dst/"progress.json",dict(stage=stage,task=task,trace=trace))
            print(stage,task,"STEP",step+1,float(loss.detach()),flush=True)
        if stage=="source" and (step+1)%80==0:observe(step+1)
    correlation_save(m,dst/"final.pt",n)
    if stage!="source":selected=n
    v=correlation_validation(m,data,plans)
    write(dst/"receipt.json",dict(stage=stage,task=task,steps=n,selected=selected,parameters=2096,
          parent=m.identity,initial=digest(dst/"initial.pt"),final=digest(dst/"final.pt"),
          source_selected=None if init is None else digest(init),source_plan=[digest(CORR/("plan_"+str(d)+".npz")) for d in range(2)],
          final_SELECT=v,trace=trace,seconds=time.monotonic()-tic,peak_bytes=torch.cuda.max_memory_allocated(),
          fresh_adam=True,target_forward=stage=="U"))
    print("DONE CORRELATION",stage,task,flush=True)


@torch.no_grad()
def correlation_score(task):
    from .target_response_run import windows
    dst=CORR/"scores"/task
    if (dst/"receipt.json").exists():return
    dst.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((ROOT/"inputs"/task/"identity.json").read_text())
    assert digest(ROOT/"inputs"/task/"numeric.npy")==cfg["numeric"]
    paths={"Z":CORR/"models/source/selected.pt"}
    if task in ("PSM","SWAT"):
        paths.update(U=CORR/"models"/("U_"+task)/"final.pt",S=CORR/"models/S/final.pt")
    models={k:correlation_model(p) for k,p in paths.items()}
    raw=torch.as_tensor(np.load(ROOT/"inputs"/task/"numeric.npy"),device="cuda")
    tic=time.monotonic();outputs={}
    lo=min(a for a,b in cfg["panels"].values());hi=max(b for a,b in cfg["panels"].values())
    for start in range(lo,hi,128):
        stop=min(start+128,hi)
        pack=models["Z"].pack(windows(raw,np.arange(start,stop)-cfg["origin"]))
        for mode,m in models.items():
            panels=cfg["panels"] if mode=="Z" else {"query":cfg["panels"]["query"]}
            if not any(max(a,start)<min(b,stop) for a,b in panels.values()):continue
            controls=("on","off","shuffle") if mode=="Z" else ("on",)
            for control in controls:
                val=m.score(pack,control).cpu().numpy()
                assert np.isfinite(val).all()
                name=mode if control=="on" else control
                for panel,(a,b) in panels.items():
                    if max(a,start)<min(b,stop):
                        outputs.setdefault(name+"_"+panel,[]).append(val[max(a,start)-start:min(b,stop)-start])
    arrays={k:np.concatenate(v) for k,v in outputs.items()}
    np.savez_compressed(dst/"scores.npz",**arrays)
    write(dst/"receipt.json",dict(task=task,variant="innovation_correlation",seed=2025,input=cfg,
          parent=models["Z"].identity,weights={k:digest(p) for k,p in paths.items()},
          bank=digest(dst/"scores.npz"),seconds=time.monotonic()-tic,score="complete correlated normal mixture NLL",
          peak_bytes=torch.cuda.max_memory_allocated()))
    print("CORR SCORE",task,flush=True)


@torch.no_grad()
def correlation_probe(stage,task=None):
    from .anchored_probe import records
    from .operating_probe import regime
    from sklearn.metrics import roc_auc_score
    dst=CORR/"models"/(stage if task is None else stage+"_"+task)
    supplement=(dst/"mechanism.csv").exists()
    existing=pd.read_csv(dst/"mechanism.csv") if supplement else None
    if supplement and "end" in existing and (existing["end"]==120).any():return
    tic=time.monotonic()
    m=correlation_model(dst/("selected.pt" if stage=="source" else "final.pt"))
    rows=[] if not supplement else existing.assign(end=191).to_dict("records")
    def compare(vals,kind,pos,neg,bank,lag,noise,end=191):
        for control in ("on","off"):
            a,b=vals[pos][control],vals[neg][control]
            rows.append(dict(stage=stage,task=task or "shared",control=control,bank=bank,kind=kind,lag=lag,noise=noise,end=end,n=len(a),
                AUC=roc_auc_score(np.r_[np.zeros(len(b)),np.ones(len(a))],np.r_[b,a]),
                difference_mean=float((a-b).mean()),difference_median=float(np.median(a-b))))
    for bank,first,ps in (("archived",680001,721031),("resampled",848021,948031),("previous_fresh_exposed",1204064,1240192)):
        for lag in (() if supplement else (4,8,16)):
            for noise in (.04,.4):
                vals={}
                for edit in ("clean","propagated","delay","weak"):
                    x,_=records(first,96,lag,noise,edit)
                    p=m.pack(x)
                    vals[edit]={c:m.score(p,c).cpu().numpy() for c in ("on","off")}
                compare(vals,"delay","delay","propagated",bank,lag,noise)
                compare(vals,"weak","weak","clean",bank,lag,noise)
        x,_=regime(ps,96)
        for end in ((120,) if supplement else (120,191)):
            vals={}
            for edit,v in x.items():
                p=m.pack(v[:,end-71:end+1])
                vals[edit]={c:m.score(p,c).cpu().numpy() for c in ("on","off")}
            compare(vals,"violation","violation","propagated",bank,8,.1,end)
            compare(vals,"legal","propagated","clean",bank,8,.1,end)
    pd.DataFrame(rows).to_csv(dst/"mechanism.csv",index=False)
    old_receipt=json.loads((dst/"mechanism.json").read_text()) if supplement else {}
    write(dst/"mechanism.json",dict(seconds=old_receipt.get("seconds",0)+time.monotonic()-tic,
          supplement_seconds=time.monotonic()-tic if supplement else 0,
          score="complete system NLL",no_oracle_receiver=True,platform_ends=[120,191]))
    print("CORR MECHANISM",stage,task,flush=True)


@torch.no_grad()
def correlation_moments():
    if (CORR/"normal_moments.csv").exists():return
    tic=time.monotonic()
    rows=[]; repeats=[];physical=[];matrices={}
    for d,source in enumerate(("TEP","HAI")):
        data=torch.load(CORR/("source_"+str(d)+".pt"),weights_only=False)
        plan=np.load(CORR/("plan_"+str(d)+".npz"))
        for role in ("fit","select"):
            item=data[role]
            for half in (0,1):
                ids=plan[role+str(half)]
                residual=item["residual"][ids].double()
                rm=residual.mean(0)
                physical.append(dict(source=source,role=role,half=half,n=len(ids),
                    residual_mean_RMS=float(rm.square().mean().sqrt()),
                    residual_MSE=float(residual.square().mean()),
                    centered_residual_variance=float((residual-rm).square().mean())))
                q=item["q"][ids].double();ld=item["ld"][ids].double();lp=item["prior"][ids].double()
                gamma=(lp-.5*(q-ld)).softmax(-1)
                for mode in (0,1):
                    z=(item["z"][ids].double()*item["tau"][ids,:,mode].double().sqrt()[...,None]).flatten(1)
                    n,dim=z.shape
                    channel=torch.arange(dim)//8
                    mask=channel[:,None]!=channel[None]
                    for weighting in ("unweighted","parent_posterior"):
                        weight=torch.ones(n,dtype=torch.float64) if weighting=="unweighted" else gamma[:,mode]
                        sw=weight.sum()
                        if sw<1e-12:
                            rows.append(dict(source=source,role=role,half=half,mode=mode,weighting=weighting,n=n,valid=False))
                            continue
                        ess=float(sw.square()/weight.square().sum())
                        weight=weight/sw
                        mean=(z*weight[:,None]).sum(0)
                        second=(z.mT*weight)@z
                        outer=mean[:,None]*mean[None,:]
                        cov=second-outer
                        totaloff,meanoff,covoff=(a[mask] for a in (second,outer,cov))
                        projection=float((meanoff*totaloff).sum()/totaloff.square().sum().clamp_min(1e-30))
                        rows.append(dict(source=source,role=role,half=half,mode=mode,weighting=weighting,n=n,
                            effective_n=ess,weight_sum=float(sw),valid=True,white_mean_RMS=float(mean.square().mean().sqrt()),
                            white_second_diagonal_mean=float(second.diagonal().mean()),
                            cross_second_Frobenius=float(totaloff.norm()),centered_cross_Frobenius=float(covoff.norm()),
                            mean_outer_cross_Frobenius=float(meanoff.norm()),mean_outer_projection_share=projection,
                            mean_outer_norm_ratio=float(meanoff.norm()/totaloff.norm().clamp_min(1e-30))))
                        key=(source,role,half,mode,weighting)
                        matrices[key]=(mean,second,cov,outer)
            for mode in (0,1):
                for weighting in ("unweighted","parent_posterior"):
                    a=matrices.get((source,role,0,mode,weighting))
                    b=matrices.get((source,role,1,mode,weighting))
                    if a is None or b is None:continue
                    for j,name in ((1,"uncentered_second"),(2,"centered_covariance"),(3,"mean_outer")):
                        av,bv=a[j][mask],b[j][mask]
                        repeats.append(dict(source=source,role=role,mode=mode,weighting=weighting,structure=name,
                            cosine=float(torch.nn.functional.cosine_similarity(av,bv,dim=0)),
                            norm_early=float(av.norm()),norm_late=float(bv.norm())))
    pd.DataFrame(rows).to_csv(CORR/"normal_moments.csv",index=False)
    pd.DataFrame(repeats).to_csv(CORR/"normal_repeatability.csv",index=False)
    pd.DataFrame(physical).to_csv(CORR/"normal_physical.csv",index=False)
    np.savez_compressed(CORR/"normal_moment_matrices.npz",
        **{"_".join(map(str,k))+"_"+name:v.numpy() for k,values in matrices.items()
           for name,v in zip(("mean","second","covariance","mean_outer"),values)})
    write(CORR/"moments.json",dict(seconds=time.monotonic()-tic,nonoverlap_full72=True,
          roles=["fit","select"],halves="within each original record, no cross-half footprint",
          no_target_calibration=True,posterior_moments_are_descriptive=True))
    print("NORMAL MOMENTS COMPLETE",flush=True)


def correlation_queue(j):
    tic=time.monotonic()
    if j in (0,1):
        task=("PSM","SWAT")[j]
        correlation_train("U",task)
        correlation_probe("U",task)
        while not (CORR/"models/S/receipt.json").exists():time.sleep(2)
        correlation_score(task)
    else:
        if j==2:
            correlation_train("S")
            correlation_probe("source")
            correlation_probe("S")
        for task in [t for t in c880_tasks() if t.startswith("machine")][j-2::2]:
            correlation_score(task)
    write(CORR/("worker_"+str(j)+".json"),dict(worker=j,seconds=time.monotonic()-tic))


def correlation_collect():
    from .revision_metrics import measure
    import csv
    paths=sorted((CORR/"scores").glob("*/receipt.json"))
    assert len(paths)==30
    tic=time.monotonic()
    for p in paths:measure(p)
    def read(p):
        with p.open(newline="") as f:return list(csv.DictReader(f))
    def save(rows,p):
        keys=list(dict.fromkeys(k for r in rows for k in r))
        with p.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    rows=[r for p in paths for r in read(p.parent/"metrics.csv")]
    save(rows,CORR/"entity.csv")
    states=[]
    for p in (CORR/"models").glob("*/receipt.json"):
        r=json.loads(p.read_text())
        states.append({k:v for k,v in r.items() if k not in ("trace","source_plan")})
    assert len(states)==4
    save(states,CORR/"manifest.csv")
    mech=[]
    for p in (CORR/"models").glob("*/mechanism.csv"):mech.extend(read(p))
    save(mech,CORR/"mechanism.csv")
    identities=[]
    for p in paths:
        r=json.loads(p.read_text())
        for mode,sha in r["weights"].items():
            panels=r["input"]["panels"] if mode=="Z" else {"query":r["input"]["panels"]["query"]}
            for panel,(lo,hi) in panels.items():
                identities.append(dict(task=r["task"],state=mode,panel=panel,start=lo,stop=hi,n=hi-lo,
                    input=r["input"]["numeric"],plan=r["input"]["plan"],weight=sha,bank=r["bank"],parent=r["parent"]))
    save(identities,CORR/"identities.csv")
    write(CORR/"collection.json",dict(seconds=time.monotonic()-tic,banks=30,metric_rows=len(rows),
          source_fits=1,U=2,S=1,seed=2025,SMD_Z=28,SMD_U=0,F=0))
    print("CORRELATION COLLECTED",len(rows),flush=True)


@torch.no_grad()
def correlation_verify():
    from .innovation_correlation import covariance_correlation
    import hashlib
    tic=time.monotonic()
    paths=[CORR/"models/source/selected.pt"]+[CORR/"models"/s/"final.pt" for s in ("U_PSM","U_SWAT","S")]
    data,plans=correlation_load_source()
    rows=[];input_checks=[];parent_hashes=[]
    from .train import batches
    example=next(batches(normal_groups("source")["select"],np.random.default_rng(982015),2))
    for path in paths:
        m=correlation_model(path)
        assert not any(p.requires_grad for p in m.parent.parameters())
        ph=hashlib.sha256()
        for name,value in m.parent.state_dict().items():
            ph.update(name.encode());ph.update(value.detach().cpu().numpy().tobytes())
        parent_hashes.append(ph.hexdigest())
        raw=m.pack(example,True)
        current=example.clone();current[:,64:,0]+=7
        changed=m.pack(current,True)
        for field in ("context","location","precision","sender","gain","prior","tau"):
            torch.testing.assert_close(raw[field],changed[field],atol=0,rtol=0)
        shifted=example.clone();shifted[:,:64,0]+=4
        sh=m.pack(shifted)
        before_b=m.loadings(raw["context"]);after_b=m.loadings(sh["context"])
        shift_error=float((before_b-after_b).abs().max())
        assert shift_error<2e-5
        kp,_,_=covariance_correlation(before_b)
        ks,_,_=covariance_correlation(m.loadings(raw["context"],"shuffle"))
        perm=torch.arange(before_b.size(1),device="cuda").roll(-1)
        coordinates=(perm[:,None]*8+torch.arange(8,device="cuda")).flatten()
        torch.testing.assert_close(ks,kp[:,coordinates][:,:,coordinates],atol=1e-12,rtol=1e-12)
        input_checks.append(dict(state=path.parent.name,new_B_level_shift_error=shift_error,
              current_Y_parameter_error=0.,shuffle_is_exact_block_permutation=True,
              min_K_eigen=float(torch.linalg.eigvalsh(kp).min())))
        for d in range(2):
            ids=plans[d]["select"]
            values=[]
            for j in range(0,len(ids),128):
                p=correlation_take(data[d]["select"],ids[j:j+128])
                a=m.score(p,"on",True);off=m.score(p,"off")
                shuffle=m.score(p,"shuffle")
                values.append(dict(on=a["score"],off=off,shuffle=shuffle,
                    correction=a["score"]-off,logdet=a["logdet_K"],
                    norm=a["b"].flatten(2).norm(dim=-1).mean(-1),
                    cap=(a["b"].flatten(2).norm(dim=-1)>=2.999).float().mean(-1)))
            fields={k:torch.cat([v[k] for v in values]) for k in values[0]}
            rows.append(dict(state=path.parent.name,source=("TEP","HAI")[d],n=len(ids),
                **{k+"_mean":float(v.mean()) for k,v in fields.items()},
                correction_q99=float(torch.quantile(fields["correction"],.99))))
        # Source-state K changes after adaptation, while all parent tensors match.
        if path.parent.name!="source":
            initial=torch.load(path.parent/"initial.pt",weights_only=False)["mapping"]
            z=torch.load(CORR/"models/source/selected.pt",weights_only=False)["mapping"]
            assert all(torch.equal(initial[k],z[k]) for k in z)
        p=correlation_take(data[0]["select"],np.arange(2))
        b=m.loadings(p["context"])
        k,_,_=covariance_correlation(b)
        assert torch.linalg.eigvalsh(k).min()>0
    assert len(set(parent_hashes))==1
    pd.DataFrame(rows).to_csv(CORR/"normal_endpoints.csv",index=False)
    pd.DataFrame(input_checks).to_csv(CORR/"input_checks.csv",index=False)
    curve=pd.read_csv(CORR/"models/source/curve.csv")
    selected=int(curve.loc[curve.balanced.idxmin(),"step"])
    receipt=json.loads((CORR/"models/source/receipt.json").read_text())
    assert selected==receipt["selected"]
    for name in ("U_PSM","U_SWAT","S"):
        r=json.loads((CORR/"models"/name/"receipt.json").read_text())
        assert r["steps"]==2000 and r["fresh_adam"] and r["parameters"]==2096
        assert all(abs(t["loss"]-t["source"]-t["target"])<1e-7 for t in r["trace"])
        if name=="S":assert not r["target_forward"] and all(t["target"]==0 for t in r["trace"])
    write(CORR/"verification.json",dict(seconds=time.monotonic()-tic,selected=selected,parameters=2096,
          all_parent_frozen=True,parent_tensor_sha=parent_hashes[0],source_shared_across_targets=True,fresh_continuations_from_selected=True,
          complete_modes_before_logsumexp=True,only_mapping_updated=True))
    print("CORRELATION VERIFIED",flush=True)

if __name__ == "__main__":
    import sys

    if len(sys.argv) == 1:
        check()
    elif sys.argv[1] == "cross-prepare":
        cross_prepare()
    elif sys.argv[1] == "cross-check":
        cross_check()
    elif sys.argv[1] == "cross-train":
        cross_train(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv)>4 else None)
    elif sys.argv[1] == "cross-score":
        cross_score(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "cross-probe":
        cross_probe(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv)>4 else None)
    elif sys.argv[1] == "correlation-moments":
        correlation_moments()
    elif sys.argv[1] == "correlation-queue":
        correlation_queue(int(sys.argv[2]))
    elif sys.argv[1] == "correlation-collect":
        correlation_collect()
    elif sys.argv[1] == "correlation-verify":
        correlation_verify()
    elif sys.argv[1] == "correlation-plan":
        correlation_plan()
    elif sys.argv[1] == "correlation-check":
        correlation_check()
    elif sys.argv[1] == "correlation-cache":
        correlation_cache(int(sys.argv[2]))
    elif sys.argv[1] == "correlation-target":
        correlation_target_cache(sys.argv[2])
    elif sys.argv[1] == "correlation-train":
        correlation_train(sys.argv[2],sys.argv[3] if len(sys.argv)>3 else None)
    elif sys.argv[1] == "correlation-score":
        correlation_score(sys.argv[2])
    elif sys.argv[1] == "correlation-probe":
        correlation_probe(sys.argv[2],sys.argv[3] if len(sys.argv)>3 else None)
    elif sys.argv[1] == "cross-readability-control":
        readability_control()
        readability_feature_audit()
    elif sys.argv[1] == "cross-readability":
        readability_run()
    elif sys.argv[1] == "cross-posthoc":
        cross_posthoc()
    elif sys.argv[1] == "cross-verify":
        cross_verify()
    elif sys.argv[1] == "cross-queue":
        cross_queue(int(sys.argv[2]))
    elif sys.argv[1] == "cross-collect":
        cross_collect()
    elif sys.argv[1] == "c880-verify":
        c880_verify()
    elif sys.argv[1] == "c880-collect":
        c880_collect()
    elif sys.argv[1] == "c880-counterfactuals":
        c880_counterfactuals()
    elif sys.argv[1] == "c880-watch":
        c880_watch()
    elif sys.argv[1] == "c880-queue":
        c880_queue(int(sys.argv[2]))
    elif sys.argv[1] == "c880-score":
        c880_score(sys.argv[2])
    elif sys.argv[1] == "c880-probe":
        c880_probe(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "c880-prepare":
        c880_prepare()
    elif sys.argv[1] == "c880-check":
        c880_check()
    elif sys.argv[1] == "c880-train":
        c880_train(
            None if sys.argv[2] == "S" else sys.argv[2],
            "S" if sys.argv[2] == "S" else sys.argv[3],
        )
    elif sys.argv[1] == "dose-source":
        dose_source_eval(sys.argv[2])
    elif sys.argv[1] == "dose-mechanism":
        dose_mechanism(sys.argv[2])
    elif sys.argv[1] == "dose-collect":
        dose_collect()
    elif sys.argv[1] == "dose-calibrate":
        dose_calibrate()
    elif sys.argv[1] == "dose-fit":
        dose_fit(sys.argv[2])
    elif sys.argv[1] == "dose-interventions":
        dose_interventions(sys.argv[2])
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
