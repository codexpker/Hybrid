"""Post-training paired diagnostics. Labels enter only after score banks exist."""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
from .correspondence_data import batches
from .correspondence_predict import ROOT, OLD, checkpoint, predict
from .innovation_train import load
from .innovation_mechanism import network
from .model import evaluation_masks
from . import guided_synthetic as syn
from .guided_metrics import compare, mechanism
from .fusion_evaluate import read, assess, labels, SK, RAW
from .data import digest, write
from .guided_real import source_blocks
from .data import gather

TABLE = ROOT / "tables"
TAGS = ["Z", "BaseS", "BaseU", "RelationS", "RelationU", "GenericS", "GenericU"]
SYN = ["SynZ", "SynBase", "SynRelation"]


def save(name, data, table=TABLE):
    table.mkdir(exist_ok=True)
    pd.DataFrame(data).to_csv(table / (name + ".csv"), index=False)


def selected(tag):
    if tag == "SynZ":
        return network("D", 2025)
    p = ROOT / tag / "final.pt" if tag.startswith("Syn") else checkpoint(tag)
    if tag != "Z":
        assert read(p.parent / "done.json")["checkpoint"] == digest(p)
    m, ck = load(p)
    return m, digest(p)


@torch.no_grad()
def holdout(tag, *, root=ROOT, select_model=selected):
    torch.set_num_threads(1)
    start = time.monotonic()
    model, sha = select_model(tag)
    out = root / "holdout"
    out.mkdir(exist_ok=True)
    kind = "syn" if tag.startswith("Syn") else "real"
    scores = {}
    stat = []
    for d, domain in enumerate(["Synthetic"] if kind == "syn" else ["TEP", "HAI"]):
        values = []
        risk = []
        for batch in batches(kind, "select", d, 8):
            clean, swap, generic = (
                torch.as_tensor(a, device="cuda").flatten(0, 1) for a in batch
            )
            s = []
            mse = []
            for h in evaluation_masks(clean.size(-1), "cuda"):
                z = torch.cat([clean, swap, generic])
                a = model(z, h.expand(len(z), -1, -1), loss=False)
                s.append(a["score"])
                recon = a["reconstruction"][: len(clean)].flatten(-2)
                mse.append((recon - clean.mT).square().mean((1, 2)))
            values.append(torch.stack(s).mean(0).view(3, -1, 2).cpu().numpy())
            risk.append(torch.stack(mse).mean(0).cpu().numpy())
        v = np.concatenate(values, axis=1)
        scores[domain] = v
        scores[domain + "_mse"] = np.concatenate(risk)
        base = v[0]
        for edit, y in zip(["Relation", "Generic"], v[1:]):
            gaps = y.mean(1) - base.mean(1)
            row = dict(
                tag=tag,
                domain=domain,
                proxy=edit,
                n=len(base),
                gap=gaps.mean(),
                median=np.median(gaps),
                win=(gaps > 0).mean(),
                risk=np.mean(scores[domain + "_mse"]),
                mean=base.mean(),
                p50=np.median(base),
                p95=np.quantile(base, 0.95),
                p99=np.quantile(base, 0.99),
            )
            for key, alt, normal in [
                ("a", y[:, 0], base[:, 0]),
                ("b", y[:, 1], base[:, 1]),
                ("pooled", y.ravel(), base.ravel()),
            ]:
                metric = compare(normal, alt, np.inf)
                row.update({key + "_" + m: metric[m] for m in ("gap", "auc", "ap")})
            # Explicitly exclude both matched windows of the same pair in the AUC.
            delta = y[:, :, None, None] - base[None, None, :, :]
            pair = ((delta > 0) + 0.5 * (delta == 0)).mean((1, 3))
            row["other_pair_auc"] = pair[~np.eye(len(base), dtype=bool)].mean()
            stat.append(row)
    if kind == "real":
        # Historical source calibration panel, independent of new proxy training.
        x, ends = list(source_blocks())[-1]
        scores["normal"] = (
            torch.cat(
                [
                    predict(model, gather(x, ends[i : i + 16]))
                    for i in range(0, len(ends), 16)
                ]
            )
            .cpu()
            .numpy()
        )
        assert len(scores["normal"]) == 510
    save("hold_" + tag, stat, root / "tables")
    path = out / (tag + ".npz")
    np.savez(path, **scores)
    write(
        path.with_suffix(".json"),
        dict(model=sha, sha=digest(path), seconds=time.monotonic() - start),
    )


def controlled(tag):
    assert tag in SYN[1:]

    def net(name, seed):
        return selected(name)

    syn.network = net
    syn.OUT = ROOT
    syn.main(tag, 2025)


def summarize_syn():
    rows = [[], [], []]
    for tag in SYN:
        root = (
            OLD / "mechanism/D2025"
            if tag == "SynZ"
            else ROOT / "mechanism" / (tag + "2025")
        )
        assert (root / "done.json").exists()
        for k in range(6):
            pred, weak, _, _, timing = mechanism((root, k))
            for i, data in enumerate([pred, weak, timing]):
                for v in data:
                    if "read" in v and v["read"] not in ("official", "abs", "A2"):
                        continue
                    v["arm"] = tag
                    rows[i].append(v)
    for table, data in zip(["prediction", "weak", "timing"], rows):
        save(table, data)


def fetch(tag, task, panel, *, root_dir=ROOT, resolve=checkpoint):
    if root_dir == ROOT and (
        tag == "Z" or (panel == "query" and tag.startswith("Base"))
    ):
        mode = tag[-1]
        root = OLD / "banks/D" / mode
        path = root / (task + ".npz")
        meta = read(path.with_suffix(".json"))
        assert meta["sha"] == digest(path) and meta["model"] == digest(resolve(tag))
        a, b = meta["panels"][panel]
        with np.load(path) as v:
            j = v["residual"].astype(float)
            o = j + (v["prediction"].astype(float) - v["own"])
            s = np.c_[v["scores"][:, 0], abs(o).mean(1), abs(j).mean(1)]
        return a, b, s[a - meta["start"] : b - meta["start"]]
    root = root_dir / "banks" / tag
    paths = sorted(root.glob(task + "_?of6.json")) or [root / (task + ".json")]
    last = None
    pieces = []
    for p in paths:
        meta = read(p)
        assert meta["sha"] == digest(p.with_suffix(".npz")) and meta["model"] == digest(
            resolve(tag)
        )
        if pieces:
            assert last == meta["start"]
        else:
            origin = meta["start"]
        last = meta["stop"]
        pieces.append(np.load(p.with_suffix(".npz"))["values"])
    a, b = meta["panels"][panel]
    assert origin <= a < b <= last
    s = np.concatenate(pieces)
    assert len(s) == last - origin
    return a, b, s[a - origin : b - origin].astype(float)


def evaluate(args, *, root_dir=ROOT, resolve=checkpoint, tags=TAGS):
    task, panel = args
    if task.startswith("sk_"):
        seg = pd.read_csv(SK / "segments.csv").iloc[int(task[3:])]
        if not seg.ranked:
            return [], []
        name = seg.file
        truth = pd.read_csv(RAW / name, sep=";").anomaly.to_numpy()
        domain = "SKAB"
    else:
        name = task
        truth = labels(task)
        domain = "SMD" if task.startswith("machine") else task
    metrics = []
    events = []
    zmeta = read(OLD / "banks/D/Z" / (task + ".json"))
    for tag in tags:
        if panel == "public" and tag.endswith("U"):
            continue
        a, b, s = fetch(tag, task, panel, root_dir=root_dir, resolve=resolve)
        assert [a, b] == zmeta["panels"][panel]
        if root_dir == ROOT and panel == "query" and tag == "BaseS":
            aa, bb, old = fetch(tag, task, "public")
            np.testing.assert_allclose(old[a - aa : b - aa], s, atol=2e-5, rtol=2e-5)
        assert np.isfinite(s).all()
        hold = root_dir / "holdout" / (tag + ".npz")
        meta = read(hold.with_suffix(".json"))
        assert meta["sha"] == digest(hold) and meta["model"] == digest(resolve(tag))
        normal = np.load(hold)["normal"]
        cuts = np.sort(normal, axis=0)[int(np.ceil(0.95 * (len(normal) + 1))) - 1]
        key = dict(tag=tag, domain=domain, file=name, task=task, panel=panel)
        names = ["official", "own", "joint"] if panel == "query" else ["official"]
        met, ev, _ = assess(
            truth[a:b], a, dict(zip(names, s.T)), dict(zip(names, cuts)), key, True
        )
        metrics += met
        events += ev
    return metrics, events


def rank_parts(*, root_dir=ROOT, resolve=checkpoint):
    """Same two-way rank decomposition as innovation_gain.ranked, PSM QUERY only."""
    y = labels("PSM")
    parts = []
    for tag in TAGS:
        start, stop, score = fetch(
            tag, "PSM", "query", root_dir=root_dir, resolve=resolve
        )
        pos = np.asarray(y[start:stop]) > 0

        def percentile(i, j):
            ref = np.sort(score[~pos, j])
            return sum(
                np.searchsorted(ref, score[:, i], side) for side in ["left", "right"]
            ) / (2 * len(ref))

        aa, ab, ba, bb = [percentile(i, j) for i, j in ((1, 1), (1, 2), (2, 1), (2, 2))]
        normal = ((ab - aa) + (bb - ba)) / 2
        event = ((ba - aa) + (bb - ab)) / 2
        np.testing.assert_allclose(normal + event, bb - aa, atol=1e-12)
        d = np.diff(np.r_[0, pos, 0])
        for i, j in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True):
            sl = slice(i, j)
            parts.append(
                dict(
                    tag=tag,
                    start=start + i,
                    end=start + j,
                    length=j - i,
                    own=aa[sl].mean(),
                    joint=bb[sl].mean(),
                    own_level=score[sl, 1].mean(),
                    joint_level=score[sl, 2].mean(),
                    normal_side=normal[sl].mean(),
                    event_side=event[sl].mean(),
                )
            )
    save("rank_parts", parts, root_dir / "tables")


def real():
    rank_parts()
    jobs = [(p.stem, "public") for p in sorted((OLD / "banks/D/Z").glob("*.json"))] + [
        ("PSM", "query")
    ]
    assert len(jobs) == 68
    with ProcessPoolExecutor(8) as pool:
        tables = list(pool.map(evaluate, jobs))
    for name, rows in zip(["metrics", "events"], zip(*tables)):
        save(name, [v for t in rows for v in t])
    save("banks", [read(p) for p in sorted((ROOT / "banks").glob("*/*.json"))])
    save("cost", [read(p) for p in sorted((ROOT / "holdout").glob("*.json"))])


if __name__ == "__main__":
    job, *args = sys.argv[1:]
    if job == "hold":
        for tag in args:
            holdout(tag)
    elif job == "syn":
        controlled(*args)
    elif job == "summarize":
        summarize_syn()
    elif job == "real":
        real()
    else:
        raise ValueError(job)
