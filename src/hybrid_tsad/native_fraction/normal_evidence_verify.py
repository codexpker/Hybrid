"""Direct dense-window gradients, canonical score identities and final evidence assembly."""

import json
import numpy as np
import pandas as pd
import torch

from .evidence_parts import OUT
from .joint_trajectory import SEEDS, LOG2PI, sender, shift4
from .normal_evidence import sufficient, score, robust, influence, source
from .protected_eval import parent
from .revision_tail import groups
from .train import batches, write


def checks():
    rows = []
    for seed in SEEDS:
        m, _ = parent("protected", seed, "source")
        banks, b, s = source(seed, "source")
        for domain, x in zip(
            ("TEP", "HAI"),
            batches(groups("source")["select"], np.random.default_rng(991831), 32),
        ):
            with torch.no_grad():
                base, center, _, edge, g, p, ld, desc = m.structure(x)
                y = x[:, 64:].mT
                r = y - center - g[..., None] * shift4(sender(y - base, edge))
                logs, lp = m.noise(desc)
                f = sufficient(m, x)
            w = torch.tensor([0.17, -0.13, 0.29], device=x.device, requires_grad=True)
            logt = logs + np.log(2) * w[:2].tanh()
            d = 8 * y.shape[1]
            direct = (
                ((r.unsqueeze(-2) @ p @ r.unsqueeze(-1))[..., 0, 0, None] * logt.exp())
                - ld[..., None]
                - 8 * logt
                + 8 * LOG2PI
            ).sum(1)
            prior = (lp + torch.stack((w[2], -w[2])) / 2).log_softmax(-1)
            exact = -(prior - 0.5 * direct).logsumexp(-1) / d
            fast = score(f, w)
            torch.testing.assert_close(exact, fast, rtol=2e-5, atol=4e-6)
            ga = torch.autograd.grad(robust(exact, b, s).mean(), w)[0]
            gb = torch.autograd.grad(robust(fast, b, s).mean(), w)[0]
            torch.testing.assert_close(ga, gb, rtol=2e-4, atol=4e-6)
            z = score(f, torch.zeros_like(w))
            wt = influence(z, b, s)
            rows.append(
                dict(
                    domain=domain,
                    seed=seed,
                    windows=len(x),
                    score_error=float((exact - fast).abs().max().detach()),
                    gradient_error=float((ga - gb).abs().max()),
                    source_q90=float(b),
                    source_mad=float(s),
                    select_weight_mean=float(wt.mean()),
                    select_weight_min=float(wt.min()),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "numeric_checks.csv", index=False)


def finalize():
    paths = sorted((OUT / "z").glob("*/*/receipt.json"))
    assert len(paths) == 90
    z = pd.concat(
        [pd.read_csv(p.with_name("metrics.csv")).assign(init="source") for p in paths]
    )
    raw = pd.read_csv(OUT / "entity.csv")
    original = raw.query("variant=='normal_evidence' and name=='Z'")
    key = ["task", "seed", "panel", "start", "stop", "positives", "parent"]
    joint = z.merge(
        original, on=key, validate="one_to_one", suffixes=("_published", "_float64")
    )
    assert len(joint) == 180 and len(original) == 180
    joint.to_csv(OUT / "z_precision_check.csv", index=False)
    df = pd.concat([raw.drop(original.index), z], ignore_index=True)
    df.to_csv(OUT / "published_entity.csv", index=False)
    receipts = [json.loads(p.read_text()) for p in paths]
    write(
        OUT / "z_reuse.json",
        dict(
            source_parents=len(paths),
            archived_query_points=sum(x["query_reused"] for x in receipts),
            inferred_query_points=sum(x["query_inferred"] for x in receipts),
        ),
    )
    checks()


if __name__ == "__main__":
    finalize()
