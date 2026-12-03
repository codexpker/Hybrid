"""Publish source Z from the archived FP32 bank; infer only QUERY endpoints outside it."""

import json
import sys

import numpy as np
import torch

from .evidence_parts import OUT
from .joint_trajectory import SEEDS
from .normal_evidence import score, sufficient
from .protected_eval import OUT as ARCHIVE, parent
from .revision_metrics import measure
from .train import ROOT, digest, write


@torch.no_grad()
def publish(inp, seed):
    cfg = json.loads((inp / "identity.json").read_text())
    dst = OUT / "z" / inp.name / str(seed)
    path = dst / "receipt.json"
    if path.exists():
        measure(path)
        return
    m, sha = parent("protected", seed, "source")
    archived = ARCHIVE / "banks" / inp.name / f"protected_{seed}_source"
    old = json.loads((archived / "receipt.json").read_text())
    assert (
        old["parent"] == sha
        and old["input"] == cfg
        and old["bank"] == digest(archived / "scores.npz")
    )
    with np.load(archived / "scores.npz") as z:
        public = z["normal_NLL_public"]
    a, b = cfg["panels"]["public"]
    lo, hi = cfg["panels"]["query"]
    ends = np.arange(lo, hi)
    inside = (ends >= a) & (ends < b)
    query = np.empty(len(ends), dtype=public.dtype)
    query[inside] = public[ends[inside] - a]
    missing = ends[~inside]
    if len(missing):
        x = np.load(inp / "numeric.npy", mmap_mode="r")
        for j in range(0, len(missing), 192):
            p = missing[j : j + 192]
            block = torch.from_numpy(
                x[(p - cfg["origin"])[:, None] + np.arange(-71, 1)]
            ).cuda()
            query[p - lo] = (
                score(sufficient(m, block), torch.zeros(3, device="cuda")).cpu().numpy()
            )
    with np.load(OUT / "components" / inp.name / str(seed) / "scores.npz") as diag:
        np.testing.assert_allclose(query, diag["nll_query"], rtol=0.001, atol=2e-5)
    dst.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst / "scores.npz", Z_public=public, Z_query=query)
    write(
        path,
        dict(
            task=inp.name,
            seed=seed,
            parent=sha,
            input=cfg,
            variant="normal_evidence",
            bank=digest(dst / "scores.npz"),
            archived_source_bank=old["bank"],
            query_reused=int(inside.sum()),
            query_inferred=len(missing),
        ),
    )
    measure(path)


if __name__ == "__main__":
    j, n = map(int, sys.argv[1:3])
    for task, seed in [
        (t, s) for t in sorted((ROOT / "inputs").iterdir()) for s in SEEDS
    ][j::n]:
        publish(task, seed)
