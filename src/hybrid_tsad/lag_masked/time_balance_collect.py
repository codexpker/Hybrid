"""Seal identities, standalone inference, then matched QUERY evaluation."""

from concurrent.futures import ProcessPoolExecutor
from zipfile import ZipFile, ZIP_DEFLATED
from hashlib import sha256
import sys
import json
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_curve, average_precision_score
from .time_balance import (
    ROOT,
    ref,
    read,
    write,
    checkpoint,
    folder,
    SEEDS,
    DOMAINS,
    JOBS,
    digest,
    ARMS,
    load,
)
from .time_balance_score import bank
from .time_adapt_evaluate import (
    side,
    describe,
    parts,
    clean,
    labels,
    events,
    subset_metrics,
)

TAB = ROOT / "tables"
STAGES = ("Z", "S", "U0", *ARMS)


def archive(
    *,
    ROOT=ROOT,
    TAB=TAB,
    checkpoint=checkpoint,
    ARMS=ARMS,
    STAGES=STAGES,
    filename="Balance.zip",
    note="Includes Z, S, both U0 and all 18 new target models.",
    example="PSM-U3",
    extras=(),
):
    TAB.mkdir(exist_ok=True, parents=True)
    rows = []
    curves = []
    updates = []
    manifest = []
    fit = [read(ROOT / f"fit{s}.json") for s in SEEDS]
    write(TAB / "fit.json", fit)
    with ZipFile(ROOT / filename, "w", compression=ZIP_DEFLATED) as z:
        with ZipFile(ref.ROOT / "TimeG.zip") as old:
            for n in old.namelist():
                if n.startswith("src/"):
                    z.writestr(n, old.read(n))
        for path, name in extras:
            z.write(path, name)
        z.writestr(
            "README.md",
            f"""# Time-G independent inference
{note} Per seed, SMD shares a single set of parameters across the 28 machines. Use PyTorch, NumPy and torch-frft. Inputs are float32 arrays of shape (batch,192,channels) in the historical order and original standardized coordinates. Do not cross file boundaries.

    export PYTHONPATH=src
    python -m hybrid_tsad.lag_masked.correspondence_predict infer models/2025/{example}.pt windows.npy scores.npy cpu

Use Z.pt and S.pt for shared references. Column zero is the deployment score at the last sample. Columns one and two are own and joint diagnostic residuals. Verify MANIFEST.sha256 before use. For authorized internal use only.
""",
        )
        for s in SEEDS:
            start, sha = (
                load(checkpoint("PSM", s, "Z"), "cpu")[0],
                digest(checkpoint("PSM", s, "Z")),
            )
            for d, k in [("shared", "Z"), ("shared", "S")] + [
                (d, k) for d in DOMAINS for k in STAGES[2:]
            ]:
                dom = "PSM" if d == "shared" else d
                p = checkpoint(dom, s, k)
                h = digest(p)
                m, state = load(p, "cpu")
                assert m.cell == "C"
                key = dict(seed=s, domain=d, stage=k)
                path = f"models/{s}/" + (k if d == "shared" else d + "-" + k) + ".pt"
                if k in ARMS:
                    meta = read(p.parent / "done.json")
                    old = read(ref.paths(d, s) / "verified.json")
                    assert (
                        meta["checkpoint"] == h
                        and state["step"] == 2000
                        and meta["parent"] == sha
                    )
                    assert all(
                        old[x] == meta[x]
                        for x in [
                            "target",
                            "plan",
                            "pairs",
                            "scale",
                            "weight",
                            "config",
                            "parent",
                        ]
                    )
                    assert digest(ROOT / f"fit{s}.json") == meta["fit"]
                    manifest.append(meta)
                    vals = [
                        json.loads(row)
                        for row in (p.parent / "curve.jsonl").read_text().splitlines()
                    ]
                    assert len(vals) == 21 and vals[-1]["step"] == 2000
                    curves.extend([dict(**key, **q) for q in vals])
                else:
                    meta = read(p.with_name("done.json")) if k != "Z" else {}
                    if k != "Z":
                        assert meta["checkpoint"] == h
                for step in (
                    [100, 1000, 1995, 2000] if k.startswith("U") else [state["step"]]
                ):
                    here = p if step == state["step"] else p.with_name(f"step{step}.pt")
                    obj = m if here == p else load(here, "cpu")[0]
                    dist = {
                        n: (v.detach() - dict(start.named_parameters())[n])
                        .square()
                        .sum()
                        .item()
                        for n, v in obj.named_parameters()
                    }

                    def norm(prefix):
                        return np.sqrt(
                            sum(
                                t
                                for n, t in dist.items()
                                if n.startswith(prefix)
                                and not (prefix == "read." and n.startswith("read.ar"))
                            )
                        )

                    updates.append(
                        dict(
                            **key,
                            step=step,
                            sha=digest(here),
                            total=norm(""),
                            encoder=norm("encoder."),
                            head=norm("head."),
                            read=norm("read."),
                            ar=norm("read.ar"),
                        )
                    )
                out = ROOT / path
                out.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    dict(
                        model_type="innovation_C", model=state["model"], source=h, **key
                    ),
                    out,
                )
                z.write(out, path)
                rows.append(
                    dict(
                        **key,
                        path=path,
                        training=h,
                        export=digest(out),
                        step=state["step"],
                        seconds=meta.get("seconds"),
                    )
                )
        write(TAB / "weights.json", rows)
        z.write(TAB / "weights.json", "weights.json")
        z.writestr(
            "MANIFEST.sha256",
            "".join(
                sha256(z.read(n)).hexdigest() + "  " + n + "\n" for n in z.namelist()
            ),
        )
    write(TAB / "training.json", manifest)
    for name, r in [("models", rows), ("training", curves), ("updates", updates)]:
        pd.DataFrame(r).to_csv(TAB / (name + ".csv"), index=False)


def probes():
    times = []
    for d, s, k in JOBS:
        root = folder(d, s, k)
        assert read(root / "probe.json")["snapshot_version"] == 2
        times.append(dict(domain=d, seed=s, stage=k, **read(root / "probe.json")))
    for n in ["validation", "steps", "channels", "windows", "energy"]:
        t = pd.concat([pd.read_csv(folder(d, s, k) / (n + ".csv")) for d, s, k in JOBS])
        t.to_csv(TAB / (n + ".csv"), index=False)
    pd.DataFrame(times).to_csv(TAB / "probes.csv", index=False)


def evaluate(arg, *, stages=STAGES, bank=bank, checkpoint=checkpoint, prior=()):
    d, s, t, threshold = arg
    info = read(ref.INPUT / t / "identity.json")
    a, b = info["panels"]["query"]
    idx = np.arange(a, b)
    truth = np.asarray(labels(t)) > 0
    y = truth[idx]
    ok = clean(truth, idx)
    out = {n: [] for n in ("metrics", "events", "risk", "banks")}
    prev = {}
    for k in (*prior, *stages):
        path = bank(d, s, k, t)
        h = read(path.with_suffix(".json"))
        assert (
            h["model"] == digest(checkpoint(d, s, k))
            and digest(path) == h["sha"]
            and h["input"] == info["numeric"]
            and (a, b) == (h["start"], h["stop"])
        )
        if k in prior:
            with np.load(path) as f:
                prev[k] = f["values"][:, 0].astype(float)
                assert len(prev[k]) == len(idx)
            continue
        out["banks"].append(dict(h, stage=k))
        with np.load(path) as f:
            v = f["values"].astype(float)
        assert len(idx) == len(v)
        np.testing.assert_allclose(v[:, 0], v[:, 5] + v[:, 6], atol=2e-5, rtol=2e-5)
        key = dict(seed=s, stage=k, domain=d, task=t)
        score = v[:, 0]
        r = subset_metrics(idx, score, truth.astype(int), a, b)
        fp, tp, _ = roc_curve(y, score, drop_intermediate=False)
        high = score > threshold[k]
        r.update(
            **key,
            tpr5=np.interp(0.05, fp, tp),
            cut=threshold[k],
            fpr=high[~y].mean(),
            tpr=high[y].mean(),
            clean_fpr=high[ok].mean(),
            own_AP=average_precision_score(y, v[:, 1]),
            joint_AP=average_precision_score(y, v[:, 2]),
        )
        r["read_AP"] = r["joint_AP"] - r["own_AP"]
        for name, g in [("clean", ok), ("negative", ~y), ("event", y)]:
            out["risk"].append(dict(**key, group=name, n=g.sum(), **describe(v[g])))
        ranks = [side(a1, a1[~y]) for a1 in v[:, :3].T]
        np.testing.assert_allclose(ranks[0][y].mean(), r["ROC_AUC"], atol=1e-11)
        changes = {old: parts(prev[old], score, y) for old in prev}
        q = []
        for lft, rt in events(y):
            sl = slice(lft, rt)
            row = dict(
                **key,
                start=a + lft,
                end=a + rt,
                length=rt - lft,
                **describe(v[sl]),
                alarm_fraction=high[sl].mean(),
            )
            for name, rank in zip(["official", "own", "joint"], ranks):
                row[name + "_rank"] = rank[sl].mean()
            row["read_rank"] = row["joint_rank"] - row["own_rank"]
            for old, (normal, event) in changes.items():
                row[old + "_normal"] = normal[sl].mean()
                row[old + "_event"] = event[sl].mean()
            q.append(row)
        prev[k] = score
        r["event_rank"] = np.mean([i["official_rank"] for i in q])
        r["read_rank"] = np.mean([i["read_rank"] for i in q])
        r["events"] = len(q)
        out["events"].extend(q)
        out["metrics"].append(r)
    return out


def results():
    probes()
    f = pd.read_csv(TAB / "validation.csv")
    todo = []
    for d in DOMAINS:
        for s in SEEDS:
            v = f[(f.domain == d) & (f.seed == s)].set_index("stage")
            for k in STAGES:
                assert v.loc[k, "checkpoint"] == digest(checkpoint(d, s, k))
            for t in ref.members(d):
                assert all(
                    bank(d, s, k, t).with_suffix(".json").exists() for k in STAGES
                )
                todo.append((d, s, t, v.cut.to_dict()))
    with ProcessPoolExecutor(6) as pool:
        items = list(pool.map(evaluate, todo))
    for name in items[0]:
        frame = pd.DataFrame([r for v in items for r in v[name]])
        frame.to_csv(TAB / (name + ".csv"), index=False)
        print(name, len(frame), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for action in sys.argv[1:]:
        {"archive": archive, "results": results}[action]()
