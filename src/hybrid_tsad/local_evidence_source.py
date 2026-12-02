"""Train the shared local head on frozen features of legal SOURCE FIT records."""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .local_evidence import EvidenceHead, local_inputs, matrices
from .native_v_conditioning import sha
from .timeradar_history_experiment import get_source
from .timeradar_history_paper import read
from .trajectory_experiment import dump
from .unified_lag import edited_views
from .unified_lag_edge_cached import history_slopes
from .unified_lag_features import restore
from .unified_lag_source import source_data

EDGE = Path("results/unified_lag_edge_v1")
OUT = Path("results/local_evidence_v1")


def network(w, state):
    n, parent = restore(w, w / EDGE, "initial" if state == "initial" else "unified")
    n.requires_grad_(False)
    return n, parent


def new_head():
    torch.manual_seed(2025)
    return EvidenceHead().cuda()


def load_head(w, state):
    cfg = torch.load(w / OUT / f"{state}.pt", weights_only=True)
    head = new_head()
    head.load_state_dict(cfg["model"])
    return head.eval(), cfg


@torch.no_grad()
def calibrate(w, net, group, draws):
    deviations = [[] for _ in range(3)]
    vs = []
    for draw in draws:
        h, x, meta = get_source(group, draw, "cuda")
        slope = history_slopes(net, h)
        mat, _ = matrices(torch.cat([h, x], 1), slope)
        for j, a in enumerate(mat):
            deviations[j].append(a[0, :4].std(0, correction=0).flatten())
        vs.append(net(h, x, **meta)[1][0])
    v = torch.stack(vs)
    av = torch.tensor(read(w / EDGE / "source/unified/scale.json")["scale"][0], device="cuda")
    return dict(
        floors=torch.stack([torch.cat(z).quantile(0.5).clamp_min(0.001) for z in deviations]),
        aV=av,
        cap=torch.log1p(v / av).quantile(0.5),
    )


def pieces(groups, draws):
    for pool in (0, 1):
        rows = [r for r in draws if r[0] == pool]
        if rows:
            windows = [get_source(groups, r, "cuda") for r in rows]
            yield torch.cat([torch.cat([h, x], 1) for h, x, _ in windows]), len(rows)


def edit_set(x, seed):
    g = torch.Generator().manual_seed(seed)
    C = x.shape[-1]
    subset = torch.randperm(C, generator=g).to(x.device)
    mask = torch.zeros(C, dtype=torch.bool, device=x.device)
    mask[subset[: C // 2]] = True
    channel = int(subset[-1])
    env = x.new_zeros(100)
    env[-24:] = torch.linspace(0, torch.pi, 24, device=x.device).sin().square()
    pulse = env * 0.1 * (1 if seed % 2 else -1)
    weak = x.clone()
    weak[:, :, channel] += pulse
    common = x + pulse[None, :, None] / C**0.5
    views = edited_views(x, seed)
    return [*views, x, weak, common], mask, channel


@torch.no_grad()
def prepare_pair(net, win, seed, cfg):
    h, x, meta = win
    views, mask, c = edit_set(x, seed)
    v = torch.stack([net(h, t, **meta)[1][0] for t in views])
    seq = torch.cat([torch.cat([h, t], 1) for t in views])
    local = local_inputs(seq, history_slopes(net, h).expand(len(seq), -1), cfg["floors"])
    return local, torch.log1p(v / cfg["aV"]), mask, c


def risks(head, item, cfg):
    local, v, mask, c = item
    h, pool, _ = head.embed(local, len(mask))
    local_score = head.output(h).squeeze(-1)
    # A zero reliability edge contributes zero including any output bias.
    edge_gate = local[-1]
    local_score = local_score - head.output.bias * (1 - edge_gate)
    s = v + head.delta(pool, cfg["cap"])
    receiving, driving = local[1][0], local[2][0]
    affected = (mask[receiving] != mask[driving]) & (local[0][0, :, 1] > 0)
    # Match each endpoint's marginal edit to its common-direction counterpart.
    common_for_first = torch.where(mask[receiving], local_score[0], local_score[1])
    common_for_second = torch.where(mask[receiving], local_score[1], local_score[0])
    lag_delta = torch.stack(
        [local_score[2] - common_for_first, local_score[3] - common_for_second]
    )[:, affected]
    level = (local[0][0, :, 2] > 0) & (receiving == c)
    weak_delta = local_score[5, level] - local_score[[4, 6]][:, level]
    lag_score = s[2:4] - s[:2]
    weak_score = s[5] - s[[4, 6]]
    lag_loss = F.softplus(1 - lag_delta).mean() if lag_delta.numel() else s.sum() * 0
    local_loss = (lag_loss + F.softplus(1 - weak_delta).mean()) / 2
    end_loss = (F.softplus(1 - lag_score).mean() + F.softplus(1 - weak_score).mean()) / 2
    return (
        local_loss,
        end_loss,
        torch.stack(
            [
                lag_delta.mean() if lag_delta.numel() else s.sum() * 0,
                weak_delta.mean(),
                lag_score.mean(),
                weak_score.mean(),
            ]
        ),
    )


def run(w):
    tic = time.monotonic()
    out = w / OUT
    out.mkdir(exist_ok=True, parents=True)
    # Frozen independently of target metrics and before fitting the local head.
    dump(
        out / "probe_plan.json",
        [
            [C, L, 2312000 + 1000 * C + 100 * L + i]
            for C in (25, 31)
            for L in (1, 4, 8)
            for i in range(16)
        ],
    )
    groups = source_data(w)
    with np.load(w / EDGE / "plans.npz") as p:
        plan = p["source"]
        select = p["select"]
    net, parent = network(w, "full")
    head = new_head()
    cfg = calibrate(w, net, groups["fit"], plan[:2].reshape(-1, 3))
    initial, initial_parent = network(w, "initial")
    init_cfg = calibrate(w, initial, groups["fit"], plan[:2].reshape(-1, 3))
    torch.save(
        dict(**init_cfg, model=new_head().state_dict(), parent=initial_parent, step=0),
        out / "initial.pt",
    )
    opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    sel_pairs = [
        prepare_pair(net, get_source(groups["select"], r, "cuda"), 3381000 + i, cfg)
        for i, r in enumerate(select)
    ]

    def normal(draws, group):
        terms = []
        for seq, n in pieces(group, draws):
            with torch.no_grad():
                tokens = local_inputs(seq, history_slopes(net, seq[:, :-100]), cfg["floors"])
            pool = head.embed(tokens, seq.shape[-1])[1]
            terms.append(head.delta(pool, cfg["cap"]).square().sum())
        return sum(terms) / len(draws)

    best = float("inf")
    curve = []
    train = []
    for step in range(241):
        if step % 40 == 0:
            with torch.no_grad():
                a, b, g = zip(*(risks(head, item, cfg) for item in sel_pairs))
                normal_risk = normal(select, groups["select"])
                aa = torch.stack(a).mean()
                bb = torch.stack(b).mean()
                risk = float(aa + bb + normal_risk)
                row = dict(
                    step=step,
                    local=float(aa),
                    endpoint=float(bb),
                    normal_delta_sq=float(normal_risk),
                    gaps=torch.stack(g).mean(0).tolist(),
                    risk=risk,
                )
                curve.append(row)
                dump(out / "source_select.json", curve)
                print(row, flush=True)
                if risk < best:
                    best = risk
                    torch.save(
                        dict(**cfg, model=head.state_dict(), parent=parent, step=step),
                        out / "full.pt",
                    )
        if step == 240:
            break
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = 0.001 * min(1, (step + 1) / 24)
        keep = normal(plan[step], groups["fit"])
        keep.backward()
        terms = []
        for j, r in enumerate(plan[step, :2]):
            pair = prepare_pair(
                net, get_source(groups["fit"], r, "cuda"), 2025000 + 2 * step + j, cfg
            )
            loc, score, gaps = risks(head, pair, cfg)
            ((loc + score) / 2).backward()
            terms.append([float(loc.detach()), float(score.detach()), *gaps.detach().tolist()])
        assert all(torch.isfinite(p.grad).all() for p in head.parameters())
        opt.step()
        train.append(
            dict(
                step=step + 1, normal_delta_sq=float(keep.detach()), pair=np.mean(terms, 0).tolist()
            )
        )
    dump(out / "source_curve.json", train)
    dump(
        out / "source.json",
        dict(
            parent=parent,
            head=sha(out / "full.pt"),
            initial=sha(out / "initial.pt"),
            plans=sha(w / EDGE / "plans.npz"),
            seed=2025,
            steps=240,
            selected_step=min(curve, key=lambda r: r["risk"])["step"],
            parameters=sum(p.numel() for p in head.parameters()),
            floors=cfg["floors"].tolist(),
            aV=float(cfg["aV"]),
            cap=float(cfg["cap"]),
            seconds=time.monotonic() - tic,
            peak_bytes=torch.cuda.max_memory_allocated(),
            target_data=False,
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(Path(sys.argv[1]).resolve())
