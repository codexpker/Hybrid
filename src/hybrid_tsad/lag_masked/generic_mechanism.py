"""Synthetic comparison, one training seed. Reuse normal calibration, cells and thresholds."""

import sys
import time
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from .generic_structure import ROOT, get, location, read, write, digest, pred
from . import guided_synthetic as g, correspondence_evaluate as ev
from .guided_train import OUT
from .guided_metrics import levels, compare
from .weak_readout import GRID, STRATA
from .correspondence_paired import bootstrap

NEW = ("Time", "Own", "FrFT")
OLD = {
    "SynBase": pred.ROOT / "mechanism/SynBase2025",
    "SynRelation": pred.ROOT / "mechanism/SynRelation2025",
    "D-Z": pred.OLD / "mechanism/D2025",
    "Time-Z": pred.OLD / "mechanism/C2025",
    "regression": OUT / "mechanism/regression0",
    "oracle": OUT / "mechanism/oracle0",
}
NAMES = (*NEW, *OLD)
PAIRS = (
    ("Time", "Own"),
    ("FrFT", "Time"),
    ("FrFT", "Own"),
    ("FrFT", "SynBase"),
    ("FrFT", "SynRelation"),
    ("SynRelation", "SynBase"),
)
FILES = ROOT / "mechanism"


def base(name):
    return OLD.get(name, FILES / (name + "2025"))


def model(name):
    if name in NEW:
        return get("syn", name, 2025, "G")
    if name in ("D-Z", "Time-Z"):
        return get("syn", "Time" if name == "Time-Z" else "FrFT", 2025, "Z")
    if name in ("regression", "oracle"):
        return name, None
    return ev.selected(name)


@torch.no_grad()
def strong(name):
    """Exactly the pre-existing grid's 96 confirmation backgrounds, both signs."""
    start = time.monotonic()
    g.setup(2025)
    work = FILES / "positive" / name
    work.mkdir(exist_ok=True, parents=True)
    bank = base(name)
    m, identity = model(name)
    assert read(bank / "done.json")["model"] == identity
    fit = torch.load(bank / "calibration.pt", map_location="cuda", weights_only=False)
    index = []
    for k, (lag, sig) in enumerate(STRATA):
        with np.load(bank / f"{k}.npz") as f:
            x, perm = g.batch(65000000 + k * 100000, 96, k)
            np.testing.assert_array_equal(perm, f["confirm_order"][:96])
            normal = f["confirm"][0, :96]
            np.testing.assert_array_equal(
                f["threshold"], fit["threshold"].cpu().numpy()
            )
            if (bank / f"grid{k}.npz").exists():
                with np.load(bank / f"grid{k}.npz") as grid:
                    np.testing.assert_allclose(
                        normal[:, [0, 1, 5]], grid["normal"], atol=2e-5, rtol=2e-5
                    )
                    values = grid["scores"][GRID.index((1.0, 32))]
            else:
                values = []
                for sign in (1, -1):
                    y = g.edit(x, perm[:, [0, 4]], sign * sig, 32)
                    local = g.score(g.collect(m, y, perm, lag)[0], fit["params"])[0]
                    values.append(local[:, [0, 1, 5]].cpu().numpy())
                values = np.stack(values)
            path = work / f"{k}.npz"
            np.savez(path, scores=values)
            index.append(
                dict(stratum=k, bank=digest(bank / f"{k}.npz"), positive=digest(path))
            )
    write(
        work / "done.json",
        dict(
            model=identity,
            source=name,
            banks=index,
            fit=digest(bank / "calibration.pt"),
            seconds=time.monotonic() - start,
        ),
    )
    print("positive", name, flush=True)


def run():
    initial = g.timing.BANKS, g.timing.CLEAN
    g.OUT = ROOT
    g.network = lambda name, seed: model(name)
    for name in (*OLD, *NEW):
        if name in NEW:
            while not location("syn", name, 2025, "G").with_name("done.json").exists():
                time.sleep(8)
            g.timing.BANKS, g.timing.CLEAN = initial
            g.main(name, 2025)
        if not (FILES / "positive" / name / "done.json").exists():
            strong(name)


def tables():
    output = ROOT / "tables"
    output.mkdir(exist_ok=True)
    data, risks, index = [], [], []
    rng = np.random.default_rng(409831)
    draws, dist = {}, defaultdict(list)
    for name in NAMES:
        ref = name in ("regression", "oracle")
        bank = base(name)
        receipt = read(FILES / "positive" / name / "done.json")
        index.append(
            dict(receipt, **{"score_seconds": read(bank / "done.json")["seconds"]})
        )
        for k, (lag, sig) in enumerate(STRATA):
            info = receipt["banks"][k]
            positive = FILES / "positive" / name / f"{k}.npz"
            assert (
                digest(positive) == info["positive"]
                and digest(bank / f"{k}.npz") == info["bank"]
            )
            with (
                np.load(bank / f"{k}.npz") as f,
                np.load(base("D-Z") / f"{k}.npz") as old,
                np.load(positive) as strong_data,
            ):
                for check in [
                    "confirm_order",
                    "test_order",
                    "receiver0",
                    "receiver1",
                    "receiver2",
                ]:
                    np.testing.assert_array_equal(f[check], old[check])
                v = f["prediction"].sum(0, dtype=float)
                n, sx, xx, sy, xy, _, err = v[:7]
                detail = dict(model=name, lag=lag, noise=sig)
                risks.append(
                    dict(
                        **detail,
                        visible=n / (n + v[7]),
                        visible_rmse=np.sqrt(err / n),
                        missing_rmse=np.sqrt(v[13] / v[7]),
                        slope=(xy - sx * sy / n) / (xx - sx * sx / n),
                    )
                )
                for bank_id in (
                    "confirm",
                    "test",
                    "timing0",
                    "timing1",
                    "timing2",
                    "strong",
                ):
                    delay = bank_id.startswith("timing")
                    task = (
                        "timing"
                        if delay
                        else ("strong" if bank_id == "strong" else "weak")
                    )
                    key = "confirm" if task == "strong" else bank_id
                    arr = f[key]
                    if task == "strong":
                        arr = arr[:, :96].copy()
                        arr[1:, :, [0, 1, 5], :] = strong_data["scores"]
                    r = (
                        f["receiver" + key[-1]]
                        if delay
                        else f[key + "_order"][: arr.shape[1], 4]
                    )
                    size = len(r)
                    ident = bank_id if delay else (bank_id, k)
                    if ident not in draws:
                        draws[ident] = (
                            np.vstack(
                                [
                                    np.ones(size),
                                    rng.multinomial(size, [1 / size] * size, 1000),
                                ]
                            )
                            / size
                        )
                    for rule, i in [("abs", 1) if ref else ("official", 0), ("A2", 5)]:
                        for level, s in levels(arr, r, i).items():
                            cut = f["threshold"][int(level == "system"), i]
                            meta = dict(
                                **detail,
                                task=task,
                                bank=bank_id,
                                read=rule,
                                level=level,
                                n=size,
                                cut=cut,
                            )
                            if delay:
                                ee, ll, el, le = s
                                data.append(
                                    dict(
                                        **meta,
                                        sign="both",
                                        **compare(s[:2].ravel(), s[2:], cut),
                                        early=compare(ee, el, cut)["auc"],
                                        late=compare(ll, le, cut)["auc"],
                                        interaction=(el + le - ee - ll).mean(),
                                    )
                                )
                            else:
                                for sign, y in (
                                    ("both", s[1:]),
                                    ("positive", s[1]),
                                    ("negative", s[2]),
                                ):
                                    data.append(
                                        dict(**meta, sign=sign, **compare(s[0], y, cut))
                                    )
                            if (
                                name in (*NEW, "SynBase", "SynRelation")
                                and bank_id != "test"
                            ):
                                dist[name, task, rule, level].append(
                                    bootstrap(s, 2 if delay else 1, draws[ident])
                                )
    df = pd.DataFrame(data)
    scores = [
        "auc",
        "ap",
        "fpr",
        "tpr",
        "net",
        "tpr5",
        "gap",
        "early",
        "late",
        "interaction",
    ]
    key = ["model", "task", "read", "level"]
    confirm = df[df.bank.ne("test")]
    main = confirm.query("sign=='both'").groupby(key)[scores].mean().reset_index()
    rows = []
    paired = []
    for a, b in PAIRS:
        y = confirm.set_index([*key, "bank", "sign", "noise", "lag"])[scores]
        delta = y.loc[a] - y.loc[b]
        paired.append(delta.reset_index().assign(pair=a + "-" + b))
        for task in ("weak", "timing", "strong"):
            for rule in ("official", "A2"):
                for level in ("local", "system"):

                    def sample(name):
                        return np.mean(dist[name, task, rule, level], axis=0)

                    v = sample(a) - sample(b)
                    point = delta.xs(
                        (task, rule, level, "both"),
                        level=["task", "read", "level", "sign"],
                    ).mean()
                    np.testing.assert_allclose(point["auc"], v[0], atol=1e-10)
                    lo, hi = np.quantile(v[1:], [0.025, 0.975])
                    rows.append(
                        dict(
                            pair=a + "-" + b,
                            task=task,
                            read=rule,
                            level=level,
                            **point.to_dict(),
                            auc_lo=lo,
                            auc_hi=hi,
                        )
                    )
    for table, records in {
        "synthetic": df,
        "synthetic_main": main,
        "synthetic_effects": rows,
        "synthetic_paired": pd.concat(paired),
        "response": risks,
        "synthetic_noise": confirm.groupby([*key, "noise", "sign"])[scores]
        .mean()
        .reset_index(),
    }.items():
        ev.save(table, records, output)
    write(output / "mechanism_banks.json", index)


if __name__ == "__main__":
    {"run": run, "tables": tables}[sys.argv[1]]()
