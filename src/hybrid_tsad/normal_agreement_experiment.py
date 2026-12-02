"""Fit the normal conditional law, seal it, then evaluate prespecified controlled records."""

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .local_evidence import embedding, local_inputs
from .local_evidence_source import OUT as OLD
from .local_evidence_source import load_head, network, source_data
from .native_v_conditioning import sha
from .normal_agreement import LAGS, SPAN, coordinates, endpoint, fields, fit, reference
from .normal_agreement_probe import rms, simulate
from .unified_lag_edge_cached import history_slopes
from .unified_lag_probe import generate

OUT = Path("results/normal_agreement_v1")
COMPARISONS = (
    ("extra_delay", "clean"),
    ("extra_delay", "propagated"),
    ("propagated", "clean"),
    ("weak", "clean"),
    ("weak", "weak_propagated"),
    ("self_lag", "clean"),
    ("self_lag", "self_input"),
)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plan(groups):
    source = []
    for i, rec in enumerate(groups["fit"][0]):
        source.append(("fit", "fit", 0, i, len(rec) - 100))
    for i, rec in enumerate(groups["fit"][1]):
        for t in np.linspace(512, len(rec) - 100, 10, dtype=int):
            source.append(("fit", "fit", 1, i, int(t)))
    for i, rec in enumerate(groups["select"][0]):
        source.append(("select" if i < 2 else "check", "select", 0, i, len(rec) - 100))
    rec = groups["select"][1][0]
    for role, lo, hi in (("select", 0, len(rec) // 2), ("check", len(rec) // 2, len(rec))):
        for t in np.linspace(lo + 512, hi - 100, 12, dtype=int):
            source.append((role, "select", 1, 0, int(t)))
    occupied = {}
    for stage, role, group, r, t in source:
        start = t - (256 if group == 0 else 512)
        prior = occupied.setdefault((role, group, r), [])
        assert (
            start >= 0
            and t + 100 <= len(groups[role][group][r])
            and all(start >= s or t + 100 <= a for a, s in prior)
        )
        prior.append((start, t + 100))
    return dict(
        source=source,
        simulation=[
            [c, l, 8200000 + 10000 * c + 100 * l + i]
            for c in (25, 31)
            for l in LAGS
            for i in range(24)
        ],
        earlier_lag8="archived 16 records per width",
        ridge=0.05,
        span=32,
        fit="equal domains, records and windows",
        selection="one closed-form normal fit; SELECT diagnostic only",
    )


@torch.no_grad()
def extract(net, head, cfg, arr, ref, baseline=True):
    z = torch.as_tensor(np.ascontiguousarray(arr), device="cuda", dtype=torch.float32)[None]
    h, x = z[:, :-100], z[:, -100:]
    copies, raw, _ = net(h, x, history_start=0, current_start=h.shape[1])
    assert copies.shape == (10, 1, 100, x.shape[-1])
    v = copies.var(0, correction=1).mean(-1)[0, -1]
    torch.testing.assert_close(v, raw[0])
    old = None
    if baseline:
        p, _ = embedding(net, head, z, cfg["floors"])
        old = float(torch.log1p(v / cfg["aV"]) + head.delta(p, cfg["cap"]))
    return *coordinates(arr[-100:], copies[:, 0].double().cpu().numpy(), ref), old


def normal_rows(source, model):
    out = []
    for key, (role, features, base, err, ref) in source.items():
        f = fields(features, model)
        z = (features - model["mu"]) / model["sd"]
        tau = z[:, :, 2]
        aligned = tau - z[:, :, :2] @ model["beta"]
        mis = tau - np.roll(z[:, :, :2], 1, axis=1) @ model["beta"]
        mask = ref.accepted
        out.append(
            dict(
                role=role,
                domain=("TEP", "HAI")[key[0]],
                record=key[1],
                start=key[2],
                channels=len(mask),
                admitted=int(mask.sum()),
                admitted_points=int(mask.sum() * SPAN),
                own_SSE=float(np.square(base[:, mask]).sum()),
                cross_SSE=float(np.square(err[:, mask]).sum()),
                improved_receivers=int(
                    (np.mean(base[:, mask] ** 2 - err[:, mask] ** 2, 0) > 0).sum()
                ),
                conditional_rms_median=float(np.median(ref.scale)),
                weak_peak_over_rms_median=float(np.median(0.1 / ref.scale)),
                marginal_MSE=float(np.mean(tau**2)),
                aligned_MSE=float(np.mean(aligned**2)),
                permuted_MSE=float(np.mean(mis**2)),
                tf=endpoint(f["tf"]),
                relation=endpoint(f["relation"]),
                joint=endpoint(f["joint"]),
            )
        )
    return out


@torch.no_grad()
def old_audit(w, out, net, head, cfg):
    rows = []
    with (w / OLD / "probe_points.csv").open() as f:
        previous = list(csv.DictReader(f))
    for row in previous:
        if int(row["lag"]) != 8 or row["case"] not in (
            "clean",
            "cross_shift",
            "common_shift",
            "energy_common",
        ):
            continue
        c, seed = int(row["width"]), int(row["seed"])
        n = c // 2
        variants = generate(c, seed, 8)
        arr, clean = variants[row["case"]], variants["clean"]
        z = torch.tensor(arr, dtype=torch.float32, device="cuda")[None]
        features = local_inputs(z, history_slopes(net, z[:, :-100]), cfg["floors"])
        attr, recv, send, gate = features
        selected = (
            (attr[0, :, 1] == 1) & (attr[0, :, 5] == 1) & (send[0] < n) & (recv[0] == send[0] + n)
        )
        local = head.embed(features, c)[0]
        score = (head.output(local).squeeze(-1) - head.output.bias * (1 - gate))[0, selected]
        check = float(score.mean())
        np.testing.assert_allclose(check, float(row["known_cross"]), rtol=5e-5, atol=3e-6)

        def e(v):
            return v[8:, n : 2 * n] - v[:-8, :n]

        a = attr[0, selected]
        rows.append(
            dict(
                width=c,
                seed=seed,
                case=row["case"],
                oracle_delta_rms=rms((e(arr) - e(clean))[-16:]),
                oracle_resid_rms=rms(e(arr)[-16:]),
                mean_d=float(a[:, 8].sinh().mean()),
                mean_abs_d=float(a[:, 9].sinh().mean()),
                head=check,
                edges=int(selected.sum()),
            )
        )
    table(out / "old_lag8.csv", rows)


def summarize(points):
    output = []
    for c in (25, 31):
        for lag in LAGS:
            subset = [r for r in points if r["width"] == c and r["lag"] == lag]
            for a, b in COMPARISONS:
                for method in ("tf", "relation", "head369", "joint"):

                    def values(case):
                        return np.array([r[method] for r in subset if r["case"] == case])

                    x, y = values(a), values(b)
                    output.append(
                        dict(
                            width=c,
                            lag=lag,
                            positive=a,
                            reference=b,
                            method=method,
                            n=len(x),
                            AUC=roc_auc_score(
                                np.r_[np.ones(len(x)), np.zeros(len(y))], np.r_[x, y]
                            ),
                            paired_mean=float((x - y).mean()),
                            wins=int((x > y).sum()),
                            ties=int((x == y).sum()),
                        )
                    )
    return output


def run(w, out):
    tic = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    groups = source_data(w)
    p = plan(groups)
    dump(out / "plan.json", p)
    net, parent = network(w, "full")
    head, cfg = load_head(w, "full")
    assert (
        parent == cfg["parent"]
        and sha(w / OLD / "full.pt")
        == "8dba2c030e2ac43f3e0196d83fea156cb6df1659f791c3a3ad57c1d74e30cb08"
    )
    samples = {}
    for stage, role, g, r, t in p["source"]:
        arr = np.array(groups[role][g][r][t - (256 if g == 0 else 512) : t + 100], dtype=np.float64)
        ref = reference(arr[:-100])
        features, base, err, _ = extract(net, head, cfg, arr, ref, False)
        # SELECT and FIT can use the same within-role record number.
        samples[(g, r if role == "fit" else r + 1000, t)] = (stage, features, base, err, ref)
    model = fit({k: v[1] for k, v in samples.items() if v[0] == "fit"})
    dump(out / "normal_fit.json", model)
    model_id = sha(out / "normal_fit.json")
    table(out / "source.csv", normal_rows(samples, model))
    source_sec = time.monotonic() - tic
    points = []
    for c, lag, seed in p["simulation"]:
        variants, oracle, ident = simulate(c, lag, seed)
        ref = reference(variants["clean"][:-100])
        for case, arr in variants.items():
            f, _, _, old = extract(net, head, cfg, arr, ref)
            values = fields(f, model)
            receiver = c - 1 if case in ("self_lag", "self_input") else ident[1]
            points.append(
                dict(
                    width=c,
                    lag=lag,
                    seed=seed,
                    case=case,
                    **oracle[case],
                    weak_peak_over_cond_rms=float(
                        np.max(abs(variants["weak"][:, ident[1]] - variants["clean"][:, ident[1]]))
                        / ref.scale[ident[1]]
                    ),
                    true_edge_used=bool(
                        ref.accepted[ident[1]]
                        and ref.driver[ident[1]] == ident[0]
                        and ref.lag[ident[1]] == lag
                    ),
                    admitted=int(ref.accepted.sum()),
                    head369=old,
                    **{k: endpoint(v) for k, v in values.items()},
                    true_receiver_joint=float(values["joint"][:, receiver].mean()),
                    winner=int(values["joint"].mean(0).argmax()),
                )
            )
    assert sha(out / "normal_fit.json") == model_id
    table(out / "points.csv", points)
    table(out / "comparisons.csv", summarize(points))
    check_sec = time.monotonic() - tic - source_sec
    old_audit(w, out, net, head, cfg)
    dump(
        out / "receipt.json",
        dict(
            parent=parent,
            old_head=sha(w / OLD / "full.pt"),
            normal_fit=model_id,
            frozen_plan=sha(out / "plan.json"),
            source_seconds=source_sec,
            simulation_seconds=check_sec,
            total_seconds=time.monotonic() - tic,
            peak_bytes=torch.cuda.max_memory_allocated(),
            source_forwards=len(samples),
            simulation_forwards=len(points),
            old_local_checks=128,
            target_forwards=0,
            updated_backbone_parameters=0,
            official_file=sha(w / "repos/TimeRadar/models/TimeRadar.py"),
        ),
    )


def alignment(w, out):
    """Fixed-weight diagnostic using the same one-channel roll as normal_rows."""
    tic = time.monotonic()
    model = json.loads((out / "normal_fit.json").read_text())
    receipt = json.loads((out / "receipt.json").read_text())
    assert (
        sha(out / "normal_fit.json") == receipt["normal_fit"]
        and sha(out / "plan.json") == receipt["frozen_plan"]
    )
    net, parent = network(w, "full")
    assert parent == receipt["parent"]
    with (out / "points.csv").open() as f:
        old = {(int(r["seed"]), r["case"]): r for r in csv.DictReader(f)}
    rows = []
    for c, lag, seed in json.loads((out / "plan.json").read_text())["simulation"]:
        cases, _, _ = simulate(c, lag, seed)
        ref = reference(cases["clean"][:-100])
        for case, arr in cases.items():
            features, *_ = extract(net, None, None, arr, ref, False)
            expected = float(old[seed, case]["joint"])
            np.testing.assert_allclose(
                endpoint(fields(features, model)["joint"]), expected, rtol=1e-6, atol=1e-7
            )
            rolled = features.copy()
            rolled[:, :, :2] = np.roll(features[:, :, :2], 1, axis=1)
            rows.append(
                dict(
                    width=c,
                    lag=lag,
                    seed=seed,
                    case=case,
                    aligned=expected,
                    misaligned=endpoint(fields(rolled, model)["joint"]),
                )
            )
    table(out / "alignment_points.csv", rows)
    report = []
    for c in (25, 31):
        for lag in LAGS:
            for a, b in COMPARISONS:
                for key in ("aligned", "misaligned"):

                    def sample(k):
                        return np.array(
                            [
                                r[key]
                                for r in rows
                                if (r["width"], r["lag"], r["case"]) == (c, lag, k)
                            ]
                        )

                    x, y = sample(a), sample(b)
                    report.append(
                        dict(
                            width=c,
                            lag=lag,
                            a=a,
                            b=b,
                            alignment=key,
                            AUC=roc_auc_score(
                                np.r_[np.ones(len(x)), np.zeros(len(y))], np.r_[x, y]
                            ),
                        )
                    )
    table(out / "alignment.csv", report)
    dump(
        out / "alignment_receipt.json",
        dict(
            scope="post-hoc same-weight diagnostic; prior normal-panel cyclic roll",
            forwards=len(rows),
            seconds=time.monotonic() - tic,
            normal_fit=receipt["normal_fit"],
            target_forwards=0,
        ),
    )


if __name__ == "__main__":
    import sys

    torch.set_num_threads(1)
    w = Path(sys.argv[1]).resolve()
    if sys.argv[2:] == ["--alignment"]:
        alignment(w, w / OUT)
    elif not sys.argv[2:]:
        run(w, w / OUT)
    else:
        raise SystemExit("usage: WORKSPACE [--alignment]")
