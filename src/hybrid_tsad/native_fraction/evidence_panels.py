"""Diagnostic labels are read only after endpoint selection; none of these panels fits the law."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .evidence_parts import OUT, extract
from .joint_trajectory import SEEDS, LOG2PI
from .protected_eval import parent
from .revision_tail import groups
from .train import ROOT, digest, write
from .measure import labels

PREP = Path("preparations/left_multievent_mixed_u_20261111_v1")


def spread(a, n):
    a = np.asarray(a)
    return a[np.linspace(0, len(a) - 1, min(n, len(a)), dtype=int)] if len(a) else a


def panels():
    sel = groups("source")["select"]
    rng = np.random.default_rng(88201)
    for name, recs in zip(("TEP", "HAI"), sel, strict=True):
        excluded = []
        for _ in range(64):
            j = int(rng.integers(len(recs)))
            a = int(rng.integers(len(recs[j]) - 71))
            excluded.append((j, a))
        pairs = [
            (j, a)
            for j, r in enumerate(recs)
            for a in range(0, len(r) - 71, 72)
            if all(j != k or abs(a - b) >= 72 for k, b in excluded)
        ]
        ind = spread(np.arange(len(pairs)), 1024)
        if not len(ind):
            # The 64 noise-selection windows can cover all five short SELECT runs.
            pairs = [
                (j, a)
                for j, r in enumerate(recs)
                for a in range(len(r) - 71)
                if all(j != k or abs(a - b) >= 72 for k, b in excluded)
            ]
            if not pairs:
                name += "_SELECT_overlap"
                pairs = [
                    (j, a)
                    for j, r in enumerate(recs)
                    for a in range(0, len(r) - 71, 72)
                ]
            ind = spread(np.arange(len(pairs)), 1024)
        yield (
            name + "_normal",
            np.stack([recs[pairs[i][0]][pairs[i][1] : pairs[i][1] + 72] for i in ind]),
            ind,
        )
    sw = groups("SWAT")["select"][0][0]
    ix = spread(np.arange(71, len(sw), 72), 1024)
    yield "SWAT_normal_SELECT", sw[ix[:, None] + np.arange(-71, 1)], ix
    inp = ROOT / "inputs" / "SWAT"
    cfg = json.loads((inp / "identity.json").read_text())
    data = np.load(inp / "numeric.npy", mmap_mode="r")
    with np.load(inp / "plan.npz") as plan:
        ix = spread(np.unique(plan["u"]), 4096)

    def windows(i):
        return data[i[:, None] - cfg["origin"] + np.arange(-71, 1)]

    yield "SWAT_U_FIT", windows(ix), ix
    lo, hi = cfg["panels"]["query"]
    ix = spread(np.arange(lo, hi), 8192)
    y = labels("SWAT")
    for label, mask in (
        ("end_normal", y[ix] == 0),
        ("block8_normal", y[ix[:, None] + np.arange(-7, 1)].sum(1) == 0),
        ("footprint72_normal", y[ix[:, None] + np.arange(-71, 1)].sum(1) == 0),
        ("end_event", y[ix] != 0),
    ):
        yield "SWAT_QUERY_" + label, windows(ix[mask]), ix[mask]


@torch.no_grad()
def main():
    mapping = PREP / "OFFICIAL_31_CHANNEL_MAPPING.json"
    kept = sorted(
        (r for r in json.loads(mapping.read_text())["mapping"] if not r["removed"]),
        key=lambda r: r["retained_index"],
    )
    names = [r["raw_name"] for r in kept]
    assert (
        names
        == json.loads((PREP / "FIT_ONLY_SCALER.json").read_text())["retained_raw_names"]
    )
    pd.DataFrame(kept).to_csv(OUT / "swat_mapping.csv", index=False)
    write(
        OUT / "mapping_identity.json",
        dict(
            mapping=digest(mapping),
            scaler=digest(PREP / "FIT_ONLY_SCALER.json"),
            raw_matrix="d2304906b800ea47365b864886bd83fa79de9202190f75dccb6ef7f22d00cafa",
        ),
    )
    rows = []
    for role, x, ix in panels():
        for seed in SEEDS:
            m, _ = parent("protected", seed, "source")
            cols = {}
            for block in np.array_split(x, max(1, int(np.ceil(len(x) / 128)))):
                data = torch.as_tensor(block, device="cuda", dtype=torch.float32)
                sc, aux = extract(m, data)
                e, p, logs, q, post, contrib, mass, volume, mixing = aux
                dim = e.size(1) * 8
                ld = torch.linalg.slogdet(p.double()).logabsdet
                nll_local = ((q - ld[..., None] - 8 * logs) * post[:, None]).sum(-1) / (
                    2 * dim
                )
                nll_local = nll_local + (LOG2PI / 2 + mixing[:, None]) / e.size(1)
                torch.testing.assert_close(
                    nll_local.sum(1), sc["nll"], rtol=1e-5, atol=2e-6
                )
                metrics = dict(
                    residual_signed=e.mean(-1),
                    residual_rms=e.square().mean(-1).sqrt(),
                    residual_ac_rms=e.std(-1, correction=0),
                    precision_trace=p.diagonal(dim1=-2, dim2=-1).mean(-1),
                    precision_max=torch.linalg.eigvalsh(p.double())[..., -1],
                    inherited_Q=q[..., 0] / logs[..., 0].double().exp(),
                    ratio_share=mass,
                    ratio_contribution=contrib,
                    nll_contribution=nll_local,
                    ratio_winner=mass.eq(mass.amax(1, keepdim=True)).double(),
                )
                for k in range(2):
                    metrics[f"precision_multiplier{k}"] = logs[..., k].exp()
                    metrics[f"energy{k}"] = q[..., k]
                    metrics[f"posterior{k}"] = post[:, k, None].expand_as(mass)
                for k, v in metrics.items():
                    cols.setdefault(k, []).append(v.cpu().numpy())
            for key, parts in cols.items():
                values = np.concatenate(parts)
                for c, vals in enumerate(values.T):
                    rows.append(
                        dict(
                            role=role,
                            seed=seed,
                            n=len(ix),
                            receiver=c,
                            sensor=names[c].strip() if role.startswith("SWAT") else "",
                            quantity=key,
                            mean=np.mean(vals),
                            median=np.median(vals),
                            p95=np.quantile(vals, 0.95),
                            p99=np.quantile(vals, 0.99),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "receiver_panels.csv", index=False)


if __name__ == "__main__":
    main()
