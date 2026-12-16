"""Paired replay of fixed controlled backgrounds. Roles used only in diagnostics."""

from collections import defaultdict
import numpy as np
import pandas as pd
from .design import ROOT, SOURCES, ARMS, contrasts
from .run import Entry
from ..time_visibility.freeze import ROOT as TV
from ..time_visibility.ledger import (
    BOOT,
    moment,
    named,
    detail,
    summarize,
    auc_draws,
    effects,
    CELL,
)
from ..time_generic_attribution.design import digest, info


def weights():
    # Same draws as time_visibility. One record is the sampling unit.
    rng = np.random.default_rng(409831)
    w = {}

    def draw(n):
        return np.vstack([np.ones(n), rng.multinomial(n, [1 / n] * n, BOOT)]) / n

    for k in range(6):
        w["weak", k] = draw(1024)
        w["strong", k] = draw(96)
        if not k:
            for b in range(3):
                w["timing", b] = draw(96)
    for b in range(2):
        w["platform", b] = draw(96)
    return w


def collect(
    *,
    root=ROOT,
    arms=ARMS,
    entry=Entry,
    modes=(0, 1),
    sources=SOURCES,
    changes=contrasts,
    archived=("M-N", "O-N"),
):
    out = root / "mechanism"
    out.mkdir(parents=True, exist_ok=True)
    samples = weights()
    draws = defaultdict(list)
    metrics, risks, quartets, records, banks, components = [], [], [], [], [], []
    for kind, seed in sources:
        tag = f"{kind}{seed}"
        for arm in arms:
            c = entry(seed, arm, kind)
            selected = modes if modes is not None else (int(c.full),)
            path = {"M-N": TV / tag, "O-N": TV / "trained" / tag}.get(
                arm
            ) or c.controlled
            meta = pd.read_csv(path / "complete.csv")
            key = digest(c.endpoint)
            assert (
                len(meta) == 6
                and set(meta.model) == {key}
                and key == info(c.endpoint.with_name("done.json"))["checkpoint"]
            )
            for r in meta.itertuples(index=False):
                k = r.k
                p = path / f"{k}.npz"
                assert digest(p) == r.sha256
                banks.append(
                    {
                        **r._asdict(),
                        "arm": arm,
                        "source": "archived" if arm in archived else "new",
                    }
                )
                with np.load(p) as f, np.load(TV / tag / p.name) as base:
                    tests = ["time0", "time1", "time2", "weak", "strong"] + (
                        ["platform"] if k < 2 else []
                    )
                    for name in tests:
                        for key2 in ("_support", "_order"):
                            np.testing.assert_array_equal(
                                f[name + key2], base[name + key2]
                            )
                        np.testing.assert_array_equal(
                            f[name + str(selected[0])][..., 0], base[name + "0"][..., 0]
                        )
                    for mode in selected:
                        condition = (
                            arm if mode == c.full else arm + ("→O" if mode else "→M")
                        )
                        source = dict(
                            kind=kind,
                            seed=seed,
                            arm=condition,
                            lag=r.lag,
                            noise=r.noise,
                        )
                        for pos, offset in [("aligned", 0), ("endpoint", 2)]:
                            x = f[f"mom{mode}"][offset : offset + 2]
                            for group, u in zip(
                                ["visible", "hidden", "all"], [*x, x.sum(0)]
                            ):
                                risks.append(
                                    dict(
                                        **source, position=pos, prior=group, **moment(u)
                                    )
                                )
                        for name in tests:
                            timing = name.startswith("time")
                            task = "timing" if timing else name
                            bank = (
                                int(name[-1])
                                if timing
                                else (k if name == "platform" else 0)
                            )
                            row = dict(**source, bank=bank)
                            if task == "platform":
                                row.update(lag=8, noise=0.1)
                            val = f[f"{name}{mode}"]
                            if timing:
                                flags = f[name + "_support"]
                                for group, keep in [
                                    ("hidden", ~flags[:, :, -1]),
                                    ("visible", flags[:, :, -1]),
                                    ("all", np.ones_like(flags[:, :, -1])),
                                ]:
                                    for col, field in [
                                        (3, "abs"),
                                        (4, "cosine"),
                                        (5, "local"),
                                        (8, "system"),
                                    ]:
                                        if keep.any():
                                            v = val[..., col][:, keep].astype(float)
                                            components.append(
                                                dict(
                                                    **row,
                                                    group=group,
                                                    field=field,
                                                    n=int(keep.sum()),
                                                    **{
                                                        t: y.mean()
                                                        for t, y in effects(v).items()
                                                    },
                                                )
                                            )
                            for level, col in [("local", 5), ("system", 8)]:
                                s = val[..., col].mean(-1)
                                if condition == "M-N" and task != "platform":
                                    ref = f[name + "_" + level]
                                    np.testing.assert_allclose(s, ref, atol=4e-6)
                                    s = ref
                                for direction, z in named(s, task).items():
                                    metrics.append(
                                        dict(
                                            **row,
                                            task=task,
                                            level=level,
                                            direction=direction,
                                            **summarize(z, timing),
                                        )
                                    )
                                    if (
                                        level == "system"
                                        and condition in arms
                                        and (
                                            task not in ("strong", "weak")
                                            or direction == "both"
                                        )
                                    ):
                                        w = samples[task, bank if timing else k]
                                        draws[kind, task, direction, condition].append(
                                            auc_draws(z, w)
                                        )
                                if timing:
                                    quartets.append(
                                        dict(**row, level=level, **detail(s))
                                    )
                                    records.append(
                                        pd.DataFrame(
                                            dict(
                                                id=np.arange(s.shape[1]),
                                                **dict(zip(CELL, s)),
                                                **effects(s),
                                            )
                                        ).assign(**row, level=level)
                                    )
    rows = []
    for kind, task, direction in sorted(set(k[:3] for k in draws)):
        data = {a: np.mean(draws[kind, task, direction, a], axis=0) for a in arms}
        for name, v in {**data, **changes(data)}.items():
            lo, hi = np.quantile(v[1:], [0.025, 0.975])
            rows.append(
                dict(
                    kind=kind,
                    task=task,
                    direction=direction,
                    comparison=name,
                    auc=v[0],
                    lo=lo,
                    hi=hi,
                )
            )
    pd.concat(records).to_csv(
        out / "quartets.csv.gz", index=False, compression=dict(method="gzip", mtime=0)
    )
    for name, values in dict(
        controls=metrics,
        response=risks,
        pulse=quartets,
        controlled_banks=banks,
        background_intervals=rows,
        components=components,
    ).items():
        pd.DataFrame(values).to_csv(out / (name + ".csv"), index=False)
        print(name, len(values))


if __name__ == "__main__":
    collect()
