"""Assemble complete evidence tuples before the one shared system reduction."""

import math
import torch
from ..conditional_response.campaign import wait
from .model import ROOT, STATES, SCALES, read, CFG
from .readout import adjusted, system

MAIN = "AR-MS.ResMS"
TF = "T0.raw"
COMPACT = "T0.Res4"
DIRECT = "AR16.ResMS"
PAPER = [TF, COMPACT, *[k + ".ResMS" for k in STATES], "AR16.Res16"]
ROLLBACK = ["back4", "back8", "back16", "back32", "backOther"]


def ready():
    for k in STATES:
        wait(ROOT / k / "readout.json")


def parameters():
    coeff = {}
    for k in STATES:
        f = read(ROOT / k / "readout.json")
        assert f["stream"] == CFG["old"]
        for name, row in f["fit"].items():
            coeff[k + "." + name] = row["coefficient"]
    assert len(coeff) == 14
    return coeff


class Scores:
    def __init__(self, bias, coeff):
        self.bias = bias
        self.w = {k: torch.tensor(v, device=bias.device) for k, v in coeff.items()}
        self.cut = {}
        for name, ids in [("noOwn", [2]), ("noJoint", [3]), ("noBoth", [2, 3])]:
            self.cut[name] = self.w[MAIN].clone()
            self.cut[name][ids] = 0

    def logits(self, z):
        out = {}
        for k, a in zip(STATES, z):
            out[k + ".raw"] = a[..., 0].contiguous()
            for q in ("Cal", "ResMS"):
                out[k + "." + q] = adjusted(a, self.w[k + "." + q], q)
            out[k + ".fixed"] = adjusted(a, self.w["T0.ResMS"], "ResMS")
        out[COMPACT] = adjusted(z[0], self.w[COMPACT], "Res4")
        out["AR16.Res16"] = adjusted(z[3], self.w["AR16.Res16"], "Res16")

        def replace(a, b, idx):
            return torch.stack(
                [b[:, :, j] if n in idx else a[:, :, j] for j, n in enumerate(SCALES)],
                2,
            )

        out["bridge"] = adjusted(
            replace(z[4], z[3], (16,)), self.w["T0.ResMS"], "ResMS"
        )
        for name, idx in zip(ROLLBACK, [(4,), (8,), (16,), (32,), (4, 8, 32)]):
            out[name] = adjusted(replace(z[5], z[0], idx), self.w[MAIN], "ResMS")
        for k, w in self.cut.items():
            out[k] = adjusted(z[5], w, "ResMS")
        return out

    def __call__(self, z, local=False):
        out = self.logits(z)
        scores = {k: system(v, self.bias) for k, v in out.items()}
        if local:
            return scores, {k: a.logsumexp(-1) - math.log(4) for k, a in out.items()}
        return scores


def diagnostic(z, bias):
    out = {}
    for j, n in enumerate(SCALES):
        a = z[0, :, :, j]
        out[f"prototype{n}"] = a[..., 0].logsumexp(1) - math.log(a.shape[1]) + bias
        out[f"own{n}"] = a[..., 1].abs().mean(1)
        out[f"joint{n}"] = a[..., 2].abs().mean(1)
    for i, k in enumerate(STATES):
        for t, name in [(1, "own"), (2, "joint")]:
            err = z[i, ..., t]
            out[f"{k}.{name}_mean"] = err.mean(-1).abs().mean(1)
            out[f"{k}.{name}_mae"] = err.abs().mean((1, 2))
    return out
