"""Fixed common support. The score join follows calibration and banking."""

from collections import defaultdict
import sys

import numpy as np
from ..conditional_validity import common as cv
from ..conditional_validity.statistics import auc, exp_draw, exp_groups
from ..conditional_validity.rank_uncertainty import scores as boot_auc
from .common import FIELDS, MAIN, OUT, SHARD, COMPARISONS, config, plans, table, domain
from .banks import read_bank
from .real import system_fields
from .score import relation
from .extract import split
from .synth import sign_values


def take_matched(task):
    with np.load(cv.LAYER / f"{task}.npz") as f:
        ends = f["ends"]
        old = f["views"]
    pieces = []
    for r in cv.entries(task):
        ix = ends[(ends >= r["start"]) & (ends < r["stop"])] - r["start"]
        if len(ix):
            z = np.load(FIELDS / (r["file"] + ".npy"), mmap_mode="r")
            pieces.append(z[ix])
    v = split(np.concatenate(pieces))
    cv.close(v["old"], old, 2e-5)
    with np.load(cv.LAYER / f"anchor_{task}.npz") as f:
        np.testing.assert_array_equal(ends, f["ends"])
        cv.close(v["reference"][..., 0], f["anchor"], 2e-5)
    return ends, sign_values(v)


def decomposition(view, pos, neg):
    """Use the *old* RMS secant for comparability, not a proposed signed system readout."""
    f = view["old"].astype(float).mean(1)
    norm = np.sqrt((f * f).mean(1))
    den = f.shape[1] * (norm[pos] + norm[neg])
    h = (f[pos] + f[neg]) / np.where(den > 0, den, 1)[:, None, :]

    def lin(x):
        return (h * x).sum(1)

    def values(name):
        a = view[name].astype(float).mean(1)
        return lin(a[pos]), lin(a[neg])

    plus, minus = values("signed")
    cp, cn = values("new")
    orig = norm[pos] - norm[neg]
    refp, refn = values("reference")
    cv.close(plus - minus + refp - refn, orig, 2e-5)

    def rms(x):
        return np.sqrt((x.mean(1, dtype=float) ** 2).mean(1))

    current = rms(view["new"])
    return dict(
        old_gap=orig,
        anchor=refp - refn,
        signed_case=plus,
        signed_normal=minus,
        signed_gap=plus - minus,
        positive_case=cp,
        positive_normal=cn,
        positive_gap=cp - cn,
        negative_case=plus - cp,
        negative_normal=minus - cn,
        negative_gap=(plus - cp) - (minus - cn),
        rms_case=current[pos],
        rms_normal=current[neg],
        rms_gap=current[pos] - current[neg],
    )


def pair_metrics(d):
    return cv.win(d)


def paired_stages(v, i, j, u, key, event, rows):
    for stage in ("view", "channel", "system"):
        if stage == "system":
            arrays = u
        elif stage == "channel":
            arrays = {k: f.mean(axis=1) for k, f in v.items()}
        else:
            arrays = v
        for name, x in arrays.items():
            a = x[i].reshape(len(i), -1, 4).astype(float)
            b = x[j].reshape(len(i), -1, 4).astype(float)

            # For real labels a channel is never privileged by its score or a fault identity.
            def mu(q):
                return cv.mean_event(q.mean(1), event).mean(0)

            v0 = dict(
                case=mu(a),
                control=mu(b),
                gap=mu(a - b),
                win=mu(cv.win(a - b)),
                neg_case=mu(a < 0),
                neg_control=mu(b < 0),
                zero_case=mu(a == 0),
                zero_control=mu(b == 0),
                both_negative=mu((a < 0) & (b < 0)),
                both_nonpos=mu((a <= 0) & (b <= 0)),
                erased_gap=mu((a - b) * ((a <= 0) & (b <= 0))),
            )
            for k, comp in enumerate(cv.COMP):
                rows["matched_stages"].append(
                    dict(
                        **key,
                        stage=stage,
                        field=name,
                        component=comp,
                        **{n: val[k] for n, val in v0.items()},
                    )
                )


def attribution(u0, u, seed):
    h, p = cv.cfg(seed), config(seed)
    co = np.asarray(h["k"]) / np.asarray(h["scale"]) / 4
    cn = np.asarray(p["k"]) / np.asarray(p["scale"]) / 4
    # Algebra on the registered additive terms, never a fourth scoring branch.
    feature_term = (u - u0) * (cn + co) * 0.5
    scale_term = (cn - co) * (u0 + u) * 0.5
    cv.close(feature_term + scale_term, cn * u - co * u0, 2.0e-5)
    return dict(raw=feature_term, scales=scale_term, old_term=co * u0, new_term=cn * u)


def compare_one(task, panel, old, new, ends, v, width, rows):
    plan = plans(task, panel)
    mask = plan["dist"] <= width
    a, b = plan["bounds"]
    ev = plan["event"][mask]
    ref = plan["ctl"][mask]
    pos = plan["case"][mask]
    tag = task, panel, width
    key = dict(task=task, domain=domain(task), panel=panel, width=width)
    if not len(pos):
        rows["support"].append(dict(**key, n=0, events=0, controls=0, sparse=True))
        return
    i, j = [np.searchsorted(ends, t) for t in (pos, ref)]
    assert np.array_equal(ends[i], pos) and np.array_equal(ends[j], ref)
    egroup, idx, counts = np.unique(ev, return_inverse=True, return_counts=True)
    unit = 1.0 / counts[idx]
    blocks = ref // cv.BLOCK
    _, ix = np.unique(blocks, return_inverse=True)
    pairs, codes = np.unique(np.column_stack([idx, ix]), axis=0, return_inverse=True)
    tiny = len(counts) < 2 or not ix.max()

    def draw():
        yield unit[None]
        if not tiny:
            for weights in exp_groups(tag, len(pairs), pairs):
                yield weights[:, codes] * unit

    rows["support"].append(
        dict(
            **key,
            n=len(ev),
            events=len(egroup),
            controls=len(np.unique(ref)),
            sparse=tiny,
        )
    )
    origin = cv.axis(task)[0]
    u0 = old[ends - origin].astype(float)
    u = new[ends - origin].astype(float)
    paired_stages(v, i, j, dict(old=u0, new=u), key, ev, rows)
    dec = decomposition(v, i, j)
    cv.close(dec["rms_gap"], u[i] - u[j], 2e-5)
    vector = {
        n + "_" + c: x[:, r] for n, x in dec.items() for r, c in enumerate(cv.COMP)
    }
    pool = defaultdict(list)
    avectors = defaultdict(list)
    for s in cv.SEEDS:
        q = read_bank(task, panel, s)
        # Existing R0 is the old unscaled relational term. Rnew follows the same definition.
        scores = {name: (q[name][pos - a], q[name][ref - a]) for name in (*MAIN, "E-S")}
        for name, data, h in [("R0", u0, cv.cfg(s)), ("Rnew", u, config(s))]:
            scores[name] = (relation(data[i], h), relation(data[j], h))
        wins = {}
        for name, (case, ctl) in scores.items():
            gap = case - ctl
            wins[name] = pair_metrics(gap)
            pool["gap_" + name].append(gap)
            pool["win_" + name].append(wins[name])
            x = auc(case, ctl, unit, unit)
            if name != "E-S":
                z = boot_auc(case, ctl, draw())
                cv.close(x, z[0], 1e-9)
                avectors[name].append(z if not tiny else np.repeat(x, cv.NREP + 1))
            rows["matched_seed"].append(
                dict(
                    **key,
                    seed=s,
                    score=name,
                    n=len(pos),
                    events=len(counts),
                    auc=x,
                    win=np.average(wins[name], weights=unit),
                    gap=np.average(gap, weights=unit),
                    point_win=wins[name].mean(),
                    case=np.average(case, weights=unit),
                    control=np.average(ctl, weights=unit),
                )
            )
        for p, r in COMPARISONS:
            delta = wins[p] - wins[r]
            pair = p + "-" + r
            for which, d in (
                ("repair", np.maximum(delta, 0)),
                ("loss", np.maximum(-delta, 0)),
                ("net", delta),
            ):
                pool[which + "_" + pair].append(d)
        for name, x in attribution(u0, u, s).items():
            for comp, values in zip(cv.COMP, x.T):
                pool[name + "_" + comp].append(values[i] - values[j])
    for name, seq in pool.items():
        vector[name] = np.mean(seq, axis=0)
    point = np.column_stack(list(vector.values()))
    evmean = cv.mean_event(point, ev)
    allmean = evmean.mean(0)
    mu = dict(zip(vector, allmean))
    cv.close(mu["net_Excess-Time"], mu["win_Excess"] - mu["win_Time"], 1.0e-10)
    cv.close(
        sum(mu["scales_" + c] + mu["raw_" + c] for c in cv.COMP),
        mu["gap_Excess"] - mu["gap_Uniform"],
        1.0e-8,
    )
    for j, e in enumerate(egroup):
        rows["paired_events"].append(
            dict(
                **key,
                event=int(e),
                n=int(counts[j]),
                start=plan["starts"][e],
                stop=plan["stops"][e],
                **{
                    k: x
                    for k, x in zip(vector, evmean[j])
                    if k.startswith(("gap_", "win_", "net_", "loss_", "repair_"))
                },
            )
        )
    draws, sparse = exp_draw(point, blocks, tag, ev)
    assert sparse == tiny
    vals = np.vstack([allmean, draws])
    keys = list(vector)
    for name, arrays in avectors.items():
        keys.append("auc_" + name)
        vals = np.column_stack([vals, np.mean(arrays, 0)])
    for name, x in zip(keys, vals.T):
        lo, hi = np.quantile(x[1:], [0.025, 0.975]) if not sparse else (None, None)
        rows["unit_effects"].append(
            dict(**key, term=name, mean=x[0], lo=lo, hi=hi, fixed=tiny)
        )
    cv.archive(
        OUT / "matched" / f"{task}_{panel}_{width}.npz",
        values=vals,
        keys=np.frombuffer("\n".join(keys).encode(), dtype=np.uint8),
        tiny=tiny,
    )


def run(i, n):
    assert (OUT / "sealed.json").exists()
    result = defaultdict(list)
    for task in cv.tasks()[i::n]:
        ends, v = take_matched(task)
        old, new = system_fields(task)
        for panel in ("public", "query"):
            for width in cv.WIDTHS:
                compare_one(task, panel, old, new, ends, v, width, result)
        print(task, flush=True)
    for name, rows in result.items():
        table(f"{name}_{i}", rows, SHARD / "matched")


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
