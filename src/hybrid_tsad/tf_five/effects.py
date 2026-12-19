"""All operations are per unit or per synchronized draw before taking intervals."""

import numpy as np
from .plan import PARENTS


def same(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-10, equal_nan=True)


def factors(values):
    z, a, b, c, d = [values[k] for k in PARENTS]
    out = {
        "A-Z0": a - z,
        "B-Z0": b - z,
        "C-Z0": c - z,
        "D-Z0": d - z,
        "B-A": b - a,
        "D-C": d - c,
        "C-A": c - a,
        "D-B": d - b,
        "H_mean": ((b - a) + (d - c)) * 0.5,
        "R_mean": ((c - a) + (d - b)) * 0.5,
        "I": (d - c) - (b - a),
    }
    same(out["I"], out["D-B"] - out["C-A"])
    return out


def full(table):
    # table[condition][parent] includes off.B and off.D under matched masks.
    z, s, u = [table[a] for a in ("Z", "S", "U")]
    panels = {
        **table,
        "U-S": {k: u[k] - s[k] for k in z},
        "U-Z": {k: u[k] - z[k] for k in z},
    }
    contrasts = {}
    for p in PARENTS:
        effect = dict(
            start=z[p] - z["Z0"],
            extra=s[p] - z[p],
            delta=u[p] - s[p],
            gamma=u[p] - z[p],
            overall=u[p] - z["Z0"],
            adapted=u[p] - u["Z0"],
            delta_vs_Z0=panels["U-S"][p] - panels["U-S"]["Z0"],
            gamma_vs_Z0=panels["U-Z"][p] - panels["U-Z"]["Z0"],
        )
        same(effect["overall"], effect["start"] + effect["extra"] + effect["delta"])
        contrasts[p] = effect
    fac = {a: factors(panels[a]) for a in panels}
    splits = {}
    for state, x in panels.items():
        halves = {}
        for high, low in (("B", "A"), ("D", "C")):
            off = x["off." + high]
            halves[high + low] = dict(
                total=x[high] - x[low], score=x[high] - off, trajectory=off - x[low]
            )
            if state == "Z":
                same(off, x[low])
        halves["I"] = {
            name: halves["DC"][name] - halves["BA"][name] for name in halves["DC"]
        }
        for parts in halves.values():
            same(parts["total"], parts["score"] + parts["trajectory"])
        same(halves["I"]["total"], fac[state]["I"])
        splits[state] = halves
    for tag, ref in [("U-S", "S"), ("U-Z", "Z")]:
        for key in fac[tag]:
            same(fac[tag][key], fac["U"][key] - fac[ref][key])
    return contrasts, fac, splits


def estimates(x):
    x = np.asarray(x)
    valid = x[1:][np.isfinite(x[1:])]
    lo, hi = np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)
    return dict(
        value=x[0], lo=lo, hi=hi, draws=len(valid), invalid=len(x) - 1 - len(valid)
    )


def attributes(arrays, domain, seed, metric, kind, task="real", cut="own"):
    key = dict(domain=domain, seed=seed, metric=metric, task=task, calibration=cut)
    if kind == "public":
        z = {p: arrays[p + ".Z"] for p in PARENTS}
        for name, v in factors(z).items():
            yield dict(**key, panel="public", effect=name, **estimates(v))
        for name in (
            "mismatch",
            "noErrors",
            "noContinuous",
            "noBands",
            "noW",
            "Dhead_R0",
        ):
            if name in arrays:
                yield dict(
                    **key,
                    panel="public",
                    effect=name + "-D",
                    **estimates(arrays[name] - z["D"]),
                )
        return
    groups = {
        a: {k: arrays[k + "." + arm] for k in (*PARENTS, "off.B", "off.D")}
        for a, arm in [("Z", "Z"), ("S", "S"), ("U", domain + "-U")]
    }
    common = np.logical_and.reduce(
        [np.isfinite(v) for a in groups.values() for v in a.values()]
    )
    for a in groups.values():
        for k, v in a.items():
            a[k] = np.where(common, v, np.nan)
    contrasts, fac, splits = full(groups)
    for p, values in contrasts.items():
        for code, t in values.items():
            yield dict(**key, panel="within", parent=p, effect=code, **estimates(t))
    for a, values in fac.items():
        for code, t in values.items():
            yield dict(**key, panel=a, effect=code, **estimates(t))
        for pair, parts in splits[a].items():
            for code, t in parts.items():
                yield dict(**key, panel=a, pair=pair, effect=code, **estimates(t))
