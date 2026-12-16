"""Pairing verification and public indexes. Original arrays/weights stay in the private run."""

from pathlib import Path
from time import monotonic
from hashlib import sha256
import json
import tempfile
import numpy as np
import pandas as pd
import torch
from ..time_generic_attribution.design import digest, info
from .design import PLAN, TABLES, NAMES
from .quartets import bank, folder, ROLES, masks, schedule
from .score import endpoints, infer


def export(name, rows):
    f = pd.DataFrame(rows)
    assert len(f)
    f.to_csv(TABLES / (name + ".csv"), index=False)
    return f


def materialized():
    from ..correspondence_data import generated
    from ..data import Source
    from ..guided_real import source_blocks

    src = Source()
    cuts = list(source_blocks())[-1][1]
    metadata = []
    index = []
    proposals = []
    for d, source in enumerate(NAMES):
        for role in ROLES:
            path = folder(d, role)
            meta = info(path / "done.json")
            q = bank(d, role, True)
            shuf, sample, offset, layer = schedule(role, d)
            assert meta["shuffle_seed"] == shuf and meta["sample_seed"] == sample
            names = dict(source=source, role=role)
            df = pd.read_csv(path / "index.csv", float_precision="round_trip")
            count = pd.read_csv(path / "counts.csv")
            assert len(df) == len(q) == count.accepted.sum() == meta["accepted"]
            assert meta["attempts"] == count.proposed.sum()
            assert (
                (
                    count["accepted"]
                    + count["unchanged"]
                    + count["unsupported"]
                    + count["constant"]
                )
                == count.proposed
            ).all()
            assert meta["mask_sha"] == sha256(masks(q.shape[-1]).tobytes()).hexdigest()
            shared = []
            for r in df.itertuples():
                assert r.group == r.q // 2 % 5 and offset[r.q] == r.delta
                x = (
                    src.groups["fit" if role == "fit" else "select"][d][r.record]
                    if d < 2
                    else generated(r.record, int(layer[r.q]))
                )
                assert (
                    0 if d < 2 else 192
                ) <= r.t and r.t + 192 + r.delta == r.end_exclusive <= len(
                    x
                ) == r.record_length
                if d == 2:
                    assert (
                        r.layer == layer[r.q]
                        and r.record == meta["normal_record_base"] + r.attempt
                    )
                E, L, EL, LE = q[r.q]
                np.testing.assert_array_equal(x[r.t : r.t + 192].astype("f"), E)
                np.testing.assert_array_equal(
                    x[r.t + r.delta : r.end_exclusive].astype("f"), L
                )
                i, j = r.receiver, r.sender
                other = np.arange(x.shape[1]) != i
                assert (
                    i != j
                    and np.array_equal(EL[:, other], E[:, other])
                    and np.array_equal(LE[:, other], L[:, other])
                )
                assert np.array_equal(EL[:, i], L[:, i]) and np.array_equal(
                    LE[:, i], E[:, i]
                )
                h = masks(x.shape[1])[r.group]
                idx = np.arange(r.lag, 160)
                t = idx[(h[i, idx] != h[i, -1]) & (h[j, idx - r.lag] != h[i, -1])]
                assert len(t) == r.n >= 16
                corr = []
                for u in (E, L):
                    pair = np.stack([u[t, i], u[t - r.lag, j]]).astype(float)
                    assert (np.var(pair, axis=1) * len(t) > 1e-6).all()
                    corr.append(np.corrcoef(pair)[0, 1])
                np.testing.assert_allclose(corr, [r.rho_E, r.rho_L], rtol=0, atol=1e-10)
                assert min(map(abs, corr)) >= 0.3 and np.prod(corr) > 0
                if d == 1 and role != "fit":
                    shared.append(
                        int(((cuts >= r.t) & (cuts - 191 < r.end_exclusive)).any())
                    )
            index.append(df.assign(**names))
            proposals.append(count.assign(**names))
            f = count.groupby("receiver").accepted.sum()
            metadata.append(
                dict(
                    **names,
                    accepted=len(df),
                    attempts=meta["attempts"],
                    channels=meta["channels"],
                    receivers=(f > 0).sum(),
                    top3_receiver_share=f.nlargest(3).sum() / len(df),
                    records=df.record.nunique(),
                    distinct_footprints=len(
                        df.drop_duplicates(["record", "t", "delta"])
                    ),
                    touches_HAI_calibration=sum(shared) if shared else None,
                    shuffle=shuf,
                    sample=sample,
                    gen_base=meta["normal_record_base"],
                    seconds=meta["seconds"],
                    source_index=path.as_posix(),
                    mask_sha=meta["mask_sha"],
                    tensor_sha=meta["files"]["x.npy"],
                    index_sha=meta["files"]["index.csv"],
                    counts_sha=meta["files"]["counts.csv"],
                )
            )
            print("verified", source, role, len(df), flush=True)
    export("exposure", metadata)
    export("quartets", pd.concat(index, ignore_index=True))
    export("proposals", pd.concat(proposals, ignore_index=True))


def training():
    assets = []
    steps = []
    effects = []
    checks = []
    gradients = []
    launch = []
    for c in endpoints():
        ck = c.identity()
        r = info(c.work / "done.json")
        f = info(c.base / "calibration.json")
        x = torch.load(c.endpoint, map_location="cpu", weights_only=True)
        assert (
            x["code"] == r["code"] == f["code"]
            and x["registered"] == digest(PLAN) == f["registered"]
        )
        assert x["step"] == 2000 and x["seed"] == c.seed and x["objective"] == c.arm
        assert x["parent"] == c.parent["sha256"] and x["plan"] == c.parent["plan"]
        assert x["weight"] == f["weights"][c.arm]
        assert x["config"] == digest(c.base / "calibration.json")
        assert (
            len(x["optimizer"]["state"])
            and max(float(v["step"]) for v in x["optimizer"]["state"].values()) == 2000
        )
        a = x["optimizer"]["param_groups"][0]
        assert a["lr"] == a["weight_decay"] == 0.0001
        assert r["first_grad"] == f["effects"][0]["gradient_hash"]
        assert r["curve"] == digest(c.work / "curve.jsonl")
        logs = [
            json.loads(s) for s in (c.work / "curve.jsonl").read_text().splitlines()
        ]
        assert [r["step"] for r in logs] == [1, *range(100, 2001, 100)]
        for e in logs:
            assert ("loss" in e) == (c.arm != "Normal")
            steps.append({**c.meta, **e})
        for k, v in f["first"].items():
            assert abs(logs[0][k] - v) < 1e-6
        assets.append(
            dict(
                **c.meta,
                parent_path=c.parent["path"],
                parent=c.parent["sha256"],
                path=c.endpoint.as_posix(),
                sha256=ck,
                model_type=x["model_type"],
                code=x["code"],
                plan=x["plan"],
                steps=x["step"],
                parameters=f["parameters"],
                optimizer="fresh AdamW 1e-4 wd 1e-4 clip 1",
                mode="eval + autograd",
                calibration=x["config"],
                weight=x["weight"],
                first_grad=r["first_grad"],
                curve=r["curve"],
                seconds=r["seconds"],
                peak_bytes=r["peak_bytes"],
                gpu=r["gpu"],
                quartets=0 if c.arm == "Normal" else len(c.sources) * 4000,
            )
        )
        if c.arm == "Normal":
            ident = dict(kind=c.kind, seed=c.seed)
            assert len(f["probes"]) == 16
            effects.extend({**ident, **j} for j in f["effects"])
            checks.extend({**ident, **j} for j in f["checks"])
            gradients.extend({**ident, **j} for j in f["probes"])
            launch.append(
                dict(
                    **ident,
                    **f["additive"],
                    seconds=f["seconds"],
                    plan=f["registered"],
                    code=f["code"],
                )
            )
    df = export("assets", assets)
    assert len(df) == 12 == df.sha256.nunique() and df.parent.nunique() == 4
    assert (
        df.code.nunique() == 1
        and df.groupby(["kind", "seed"]).first_grad.nunique().eq(1).all()
    )
    export("training", steps)
    export("updates", effects)
    export("checks", checks)
    export("gradients", gradients)
    export("launch", launch)


def inference():
    from ..time_generic_attribution.receipts import test_inputs
    from ..time_generic_attribution.banks import get

    ref, ends, psm, (synth, order) = test_inputs()
    rows = []
    for c in endpoints():
        sha = c.identity()
        if c.kind == "real":
            sample = "PSM public first, middle, last"
            x = psm
            truth = get(c, "PSM", ref, True)[0]["public"][
                ends - ref["panels"]["public"][0], :3
            ]
        else:
            sample = "normal 65000000..65000002"
            x = synth
            with np.load(c.controlled / "fixed2025/0.npz") as s:
                np.testing.assert_array_equal(order, s["confirm_order"][:3])
                truth = s["confirm"][0, :3, 0, :].mean(-1, keepdims=True)
        with tempfile.TemporaryDirectory() as tmp:
            t = monotonic()
            a, b = Path(tmp) / "input.npy", Path(tmp) / "scores.npz"
            np.save(a, x.astype("f"))
            infer(c.endpoint, sha, a, b, "cpu", 3)
            with np.load(b) as saved:
                assert saved["checkpoint"] == sha
                y = np.column_stack([saved[k] for k in ("official", "own", "joint")])[
                    :, : truth.shape[1]
                ]
            np.testing.assert_allclose(y, truth, atol=2e-5, rtol=2e-5)
            rows.append(
                dict(
                    **c.meta,
                    model=sha,
                    sample=sample,
                    device="cpu",
                    windows=len(x),
                    columns=y.shape[1],
                    error=np.abs(y - truth).max(),
                    seconds=monotonic() - t,
                )
            )
    export("inference", rows)


def costs():
    """Sum per-process durations separately from the observed run's elapsed time."""
    from .design import ROOT
    from ..time_generic_attribution.tables import load

    assets = load(TABLES, "assets")
    public = load(TABLES, "scores")
    mech = load(TABLES, "controlled_banks")
    mech = mech.loc[~mech.reused].drop_duplicates("model")
    assert len(mech) == len(assets) == 12 and len(public) == 648
    rows = []

    def record(stage, resource, times, windows=None):
        rows.append(
            dict(
                stage=stage,
                resource=resource,
                items=len(times),
                process_s=times.sum(),
                scored_windows=windows,
            )
        )

    record("materialize", "cpu", load(TABLES, "exposure").seconds)
    record("calibrate", "gpu", load(TABLES, "launch").seconds)
    for arm in ("Normal", "Pair", "Interaction"):
        record("train_" + arm, "gpu", assets[assets.arm.eq(arm)].seconds)
    record("source_calibration", "gpu", load(TABLES, "normal").seconds)
    record("select_quartets", "gpu", load(TABLES, "source_banks").seconds)
    record("controlled", "gpu", mech.bank_seconds + mech.positive_seconds)
    record(
        "public_query", "gpu", public.seconds, int((public.stop - public.start).sum())
    )
    record("real_metrics", "cpu", load(TABLES, "cpu_seconds").seconds)
    record("inference_checks", "cpu", load(TABLES, "inference").seconds)
    record(
        "controlled_metrics",
        "cpu",
        pd.Series(
            [info(p)["seconds"] for p in (ROOT / "controlled").glob("*/ready.json")]
        ),
    )
    export("costs", rows)
    marker = ROOT / "logs/start.utc"
    if marker.exists():
        start = pd.Timestamp(marker.read_text().strip())

        def t(p):
            return pd.Timestamp(p.stat().st_mtime, unit="s", tz="UTC")

        checkpoints = [t(c.endpoint) for c in endpoints()]
        last = max(t(Path(p)) for p in public.path)
        last_metrics = max(t(p) for p in (ROOT / "posthoc").glob("*/complete.json"))
        export(
            "elapsed",
            [
                dict(
                    start_utc=str(start),
                    last_endpoint_utc=str(max(checkpoints)),
                    last_bank_utc=str(last),
                    last_record_utc=str(last_metrics),
                    training_span_s=(max(checkpoints) - start).total_seconds(),
                    wall_to_last_record_s=(last_metrics - start).total_seconds(),
                )
            ],
        )


if __name__ == "__main__":
    import sys

    torch.set_num_threads(1)
    {"plans": materialized, "train": training, "infer": inference, "costs": costs}[
        sys.argv[1]
    ]()
