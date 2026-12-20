"""Explanatory accounting only. No edited channel index reaches inference."""

import numpy as np
from scipy.special import logsumexp
from . import actual, weak
from .weak import fetch, masks
from .common import start, finish, save, combine
from .model import DIAG, VAR, FULL
from .plan import real, PRE, ROOT, read


def moment(x, ok, n):
    # Non-overlapping blocks, aligned to the right, require complete observations.
    shape = (*x.shape[:2], -1, n)
    y = x.reshape(shape).sum(-1) / np.sqrt(n)
    valid = ok.reshape(shape).all(-1)
    return y, valid


def errors(t, info, group, ix, stats, source, rows):
    b = source["x" + t][:, 0]
    i = np.arange(len(b))[:, None, None]
    d = stats["diag"].astype(float)
    q = dict(zip(DIAG, d.transpose(2, 0, 1)))
    s = q["sender"].astype(int)
    l = q["lag"].astype(int)
    v = np.isfinite(b)
    complete = v[:, :, 32:] & v[i, s[..., None], np.arange(32, 192) - l[..., None]]
    active = q["ok"].astype(bool) & (q["rho"] != 0)
    h = stats["history"].astype(float)
    z = stats["end"].astype(float)
    mask = complete[:, :, :128]
    now = complete[:, :, 128:]
    cond = {
        "all": active,
        "high": abs(q["rho"]) >= 0.5,
        "low": abs(q["rho"]) < 0.5,
        "floor": q["floored"] > 0,
        "free": q["floored"] == 0,
        "long_tail": q["history_peak"] > 4,
        "short_tail": q["history_peak"] <= 4,
        "lag1_high": q["lag1"] >= 0.5,
        "lag1_other": q["lag1"] < 0.5,
    }
    recv = np.arange(s.shape[1])[None, :] == ix[:, None]
    for name, ok in [
        ("receiver", recv),
        ("peer_user", (s == ix[:, None]) & ~recv),
        ("unrelated", (s != ix[:, None]) & ~recv),
    ]:
        cond[name] = ok

    def data(x):
        return x.mean() if x.size else np.nan

    for n in [1, 4, 8, 16, 32]:
        a, av = moment(h, mask, n)
        u, uv = moment(z, now, n)
        for subset, g in group.items():
            for name, test in cond.items():
                valid = test & active & g[:, None]
                if not valid.any():
                    continue
                old = a[av & valid[..., None]]
                cur = u[uv & valid[..., None]]
                one = {
                    k: data(q[k][valid])
                    for k in [
                        "lag1",
                        "phi",
                        "sigma",
                        "raw_sd",
                        "history_peak",
                        "floored",
                        "sv",
                        "lag",
                        "pairs",
                    ]
                }
                den = q["support"][valid].sum()
                rows.append(
                    dict(
                        **info,
                        subset=subset,
                        group=name,
                        length=n,
                        edges=valid.sum(),
                        fallbacks=q["fallback"][valid].sum(),
                        support=den,
                        hist_n=len(old),
                        end_n=len(cur),
                        hist_rms=np.sqrt(data(old**2)),
                        end_rms=np.sqrt(data(cur**2)),
                        hist_var=old.var() if len(old) else np.nan,
                        end_var=cur.var() if len(cur) else np.nan,
                        **one,
                    )
                )


def attribution(info, a, group, ix, rows):
    # x,y are channel log partition sums; their reduction exactly removes a set without subtraction.
    log = a["parts"].astype(float)
    x, y = log[..., 0], log[..., 1]
    sender = a["diag"][:, :, 0]
    active = np.isfinite(y[:, 0, :, 0])
    receiver = np.arange(sender.shape[1])[None, :] == ix[:, None]
    peer = (sender == ix[:, None]) & ~receiver
    other = ~receiver & ~peer

    def value(a, b):
        u = logsumexp(a, axis=2)
        v = logsumexp(b, axis=2)
        return np.tanh(np.where(np.isfinite(v), u - v, 0) / 2)

    before = value(x, y)
    scores = a["w"][:, :3, :10]
    np.testing.assert_allclose(before, scores, atol=3e-6, rtol=0)
    prob = np.exp(x - logsumexp(x, axis=2, keepdims=True))
    prob = np.nan_to_num(prob)
    peak = a["peak"]
    for label, test in [
        ("receiver", receiver),
        ("peer_user", peer),
        ("unrelated", other),
    ]:
        m = test[:, None, :, None]
        mass = (prob * m).sum(2)
        replay = value(np.where(m, x[:, :1], x), np.where(m, y[:, :1], y))
        # Group-only score is descriptive. The leave-group-original replay keeps the common denominator.
        only = value(np.where(m, x, -np.inf), np.where(m, y, -np.inf))
        for subset, g in group.items():
            if not g.any():
                continue
            for j, cell in enumerate(["base", "positive", "negative"]):
                arr = dict(
                    mass=mass[:, j],
                    mass_delta=mass[:, j] - mass[:, 0],
                    group_score=only[:, j],
                    group_delta=only[:, j] - only[:, 0],
                    score=scores[:, j],
                    change=scores[:, j] - scores[:, 0],
                    abs_change=abs(scores[:, j] - scores[:, 0]),
                    replace=replay[:, j],
                    effect=before[:, j] - replay[:, j],
                    abs_effect=abs(before[:, j] - replay[:, j]),
                    max_item=peak[:, j],
                    dominant=mass[:, j] > 0.5,
                )
                result = {n: z[g].mean(0) for n, z in arr.items()}
                for i, name in enumerate(VAR):
                    rows.append(
                        dict(
                            **info,
                            subset=subset,
                            n=int(g.sum()),
                            model=name,
                            group=label,
                            cell=cell,
                            channels=active[g].sum(1).mean(),
                            in_group=(active & test)[g].sum(1).mean(),
                            **{k: v[i] for k, v in result.items()},
                        )
                    )


def margins(info, a, s, groups, rows):
    w = a["w"][:, :3]
    for subset, g in groups.items():
        if not g.any():
            continue
        for seed, scores in s.items():
            for arm, gamma in zip(["Z0", "F"], read(ROOT / f"cal{seed}.json")["gamma"]):
                limit = abs(gamma) * (1 + np.tanh(0.25))
                off = scores[g, :3, FULL.index(arm + ".off")].astype("d")
                base = off[:, 1:] - off[:, :1]
                for i, model in enumerate(VAR):
                    raw = scores[g, :3, FULL.index(arm + "." + model)].astype("d")
                    gap = raw[:, 1:] - raw[:, :1]
                    change = w[g, :, i] - w[g, :, 0]
                    delta = abs(gamma * (change[:, 1:] - change[:, :1]))
                    usable = abs(base) > 0
                    ratio = delta[usable] / abs(base[usable])
                    r = dict(
                        **info,
                        subset=subset,
                        n=g.sum(),
                        seed=str(seed),
                        model=arm + "." + model,
                        gamma=gamma,
                        wrong=(base < 0).mean(),
                        locked_wrong=(base < -limit).mean(),
                        locked_right=(base > limit).mean(),
                        fixed=((base < 0) & (gap > 0)).mean(),
                        new=((base > 0) & (gap < 0)).mean(),
                        ties=(base == 0).mean(),
                    )
                    for label, x in [
                        ("deltaW", abs(change)),
                        ("gammaDelta", abs(gamma * change)),
                        ("relative", ratio),
                        ("gap", abs(base)),
                        ("gap_delta", delta),
                    ]:
                        for q in (0.5, 0.9, 0.95, 0.99):
                            r[label + str(int(q * 100))] = (
                                np.quantile(x, q) if x.size else np.nan
                            )
                    # Compare all 2n edits with all n baselines, then remove the 2n aligned pairs.
                    n = len(raw)
                    y = np.tile([False, True, True], n)
                    stats = actual.flip(y, off.ravel(), raw.ravel(), limit)
                    for field in (
                        "wrong",
                        "locked_wrong",
                        "locked_right",
                        "fixed",
                        "new",
                        "ties",
                    ):
                        r["cross_" + field] = (
                            (n * stats[field] - r[field]) / (n - 1) if n > 1 else np.nan
                        )
                    rows.append(r)


def run():
    rec = start("diagnose")
    actual.prepare("diagnose")
    src = np.load(PRE / "inputs.npz")
    err = []
    mass = []
    margin = []
    precision = []
    strata = []
    cuts = {str(k): weak.thresholds(k) for k in weak.SEEDS}
    for t, r in real.axis(2025, "public").items():
        info = dict(domain=real.domain(t), file=r["file"], record=t)
        m, a, s = fetch(t)
        a = dict(a)
        ix = m[:, 8].astype(int)
        group = masks(t, m)
        errors(t, info, group, ix, a, src, err)
        d = dict(zip(DIAG, a["diag"][np.arange(len(m)), ix].T))
        for tag, test in [
            ("high", abs(d["rho"]) >= 0.5),
            ("floor", d["floored"] > 0),
            ("peak", d["history_peak"] > 4),
            ("lag1", d["lag1"] >= 0.5),
        ]:
            for positive in (True, False):
                use = group["normal"] & (test == positive)
                if not use.any():
                    continue
                for seed, n, val in weak.channels(m, a, s):
                    x = val[use, :3]
                    neg = x[:, 0]
                    pos = x[:, 1:].ravel()
                    q = np.sort(neg)
                    win = np.mean((x[:, 1:] > x[:, :1]) + 0.5 * (x[:, 1:] == x[:, :1]))
                    auc = (
                        q.searchsorted(pos, "left") + q.searchsorted(pos, "right")
                    ).mean() / (2 * len(q))
                    limit = cuts.get(seed, cuts["2025"])[
                        n.removeprefix("local.") if n != "raw64" else "g64"
                    ]
                    z = real.rates(neg, pos, limit)
                    if len(q) < 20:
                        z.update(fpr5=np.nan, tpr_at=np.nan)
                    strata.append(
                        dict(
                            **info,
                            group=tag,
                            positive=positive,
                            seed=seed,
                            model=n,
                            n=len(q),
                            win=win,
                            auc=auc,
                            cross=(len(q) * auc - win) / (len(q) - 1)
                            if len(q) > 1
                            else np.nan,
                            **z,
                        )
                    )
        attribution(info, a, group, ix, mass)
        margins(info, a, s, group, margin)
        for subset, g in group.items():
            w = a["w"][g, :3]
            v = [w[:, :, 0], w[:, :, 10], w[:, :, 11], a["raw64"][g]]
            old = v[0][:, 1:] == v[0][:, :1]
            for label, z in zip(["Old", "g32", "g64", "raw64"], v):
                equal = z[:, 1:] == z[:, :1]
                precision.append(
                    dict(
                        **info,
                        subset=subset,
                        model=label,
                        n=int(g.sum()),
                        pairs=equal.size,
                        ties=equal.sum(),
                        remaining=(equal & old).sum(),
                        below=(equal & (v[0][:, :1] < 1)).sum(),
                        changed_order=(
                            (
                                np.sign(z[:, 1:] - z[:, :1])
                                * np.sign(v[0][:, 1:] - v[0][:, :1])
                            )
                            < 0
                        ).sum(),
                    )
                )
    save("precision", precision)
    fr = save("layer_records", strata)
    ky = ["domain", "group", "positive", "model"]
    metrics = ["win", "auc", "cross", "fpr5", "tpr_at", "source_tpr", "source_fpr"]
    a = (
        fr.groupby(ky + ["seed", "file"])[metrics]
        .mean()
        .groupby(ky + ["seed"])
        .mean()
        .reset_index()
    )
    save("layers", combine(a, ky, metrics))
    for name, x, keys in [
        ("residual", err, ["subset", "group", "length"]),
        ("mass", mass, ["subset", "group", "model", "cell"]),
        ("weak_margin", margin, ["subset", "seed", "model"]),
    ]:
        raw = save(name + "_records", x)
        ix = ["domain"] + keys
        g = (
            raw.groupby(ix + ["file"])
            .mean(numeric_only=True)
            .groupby(ix)
            .mean()
            .reset_index()
        )
        if name == "weak_margin":
            g = combine(
                g, [n for n in ix if n != "seed"], [n for n in g if n not in ix]
            )
        save(name, g)
    finish(rec)


if __name__ == "__main__":
    run()
