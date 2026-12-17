"""Held-out clean records, paired proxies, and independent synthetic controls."""

import time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from ..lag_masked.data import Source, write
from ..conditional_local.evaluate import Score
from .events import PHASES, background, coordinated, event, quartet, normal
from .train import load, FOLDER, CONFIG


def draw(groups, domain, n):
    rng = np.random.default_rng(CONFIG["holdout_stream"] + 100 * domain)
    for j in range(n):
        x, meta = background(groups, rng, domain)
        yield "normal", normal(x, meta)
        for phase in (*PHASES, "weak"):
            yield phase, event(x, meta, rng, phase, 1 if j % 2 else -1)
        if domain == 2:
            y, details = coordinated(x, meta, rng)
            yield "legal_step", normal(y, details)
            for name, row in zip(["EE", "LL", "late", "early"], quartet(x, meta, rng)):
                yield name, row


def auc(n, p):
    return roc_auc_score(np.r_[np.zeros(len(n)), np.ones(len(p))], np.r_[n, p])


@torch.no_grad()
def run():
    start = time.monotonic()
    groups = Source().groups["select"]
    rows = []
    for old in (True, False):
        net = load(old)
        for d, domain in enumerate(["TEP", "HAI", "synthetic"]):
            samples = list(draw(groups, d, 256))
            score = Score(net, samples[0][1][0].shape[0])
            for i in range(0, len(samples), score.batch):
                block = samples[i : i + score.batch]
                x = np.stack([r[0] for _, r in block])
                z = score(torch.as_tensor(x, device="cuda").mT).cpu().numpy()
                for (kind, (_, _, label, info)), v in zip(block, z):
                    assert int(label[:, -1].max()) == int(
                        kind in ("start", "prefix", "full", "early", "late", "weak")
                    )
                    rows.append(
                        dict(
                            model="legacy" if old else "events",
                            domain=domain,
                            kind=kind,
                            system=v[0],
                            local=v[info["r"] + 1],
                            sigma=info["sigma"],
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(FOLDER / "source_scores.csv", index=False)
    out = []
    for model, part in df.groupby("model"):
        for domain, sub in part.groupby("domain"):
            for level in ("local", "system"):

                def get(k):
                    return sub[sub.kind == k][level].to_numpy()

                for kind in sub.kind.unique():
                    pos = get(kind)
                    neg = get({"early": "LL", "late": "EE"}.get(kind, "normal"))
                    row = dict(
                        model=model,
                        domain=domain,
                        level=level,
                        kind=kind,
                        n=len(pos),
                        mean=pos.mean(),
                        control=neg.mean(),
                        paired_win=(pos > neg).mean(),
                        auc=auc(neg, pos),
                    )
                    for other in part.domain.unique():
                        background_scores = part[
                            (part.domain == other) & (part.kind == "normal")
                        ][level].to_numpy()
                        row["vs_" + other] = auc(background_scores, pos)
                    out.append(row)
                if domain == "synthetic":
                    n = np.r_[get("EE"), get("LL")]
                    p = np.r_[get("late"), get("early")]
                    out.append(
                        dict(
                            model=model,
                            domain=domain,
                            level=level,
                            kind="timing",
                            n=len(p),
                            mean=p.mean(),
                            control=n.mean(),
                            auc=auc(n, p),
                        )
                    )
    pd.DataFrame(out).to_csv(FOLDER / "holdout.csv", index=False)
    write(
        FOLDER / "holdout.json",
        dict(
            seconds=time.monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
        ),
    )
    print("held out", len(df), time.monotonic() - start)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
