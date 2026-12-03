"""Same-weight interventions on the sealed trajectory density. No label-side operations here."""

import json
import sys
from pathlib import Path
import numpy as np
import torch
from . import joint_eval as joint
from .joint_trajectory import SEEDS, likelihoods
from .operating_state import parent as receiver
from .train import ROOT, digest, write

OUT = Path("results/trajectory_recovery")


def self_mean(m, h, *, return_state=False):
    """Exact history-only b=L+d from the fitted constrained receiver, with unused relation work omitted."""
    b, c, _ = h.shape
    centered = h - h.mean(-1, True)
    enc, s, *_ = m.encoded(centered.reshape(b * c, 1, 64))
    enc = enc.reshape(b, c, -1)
    s = s.reshape(b, c, 1)
    role = m.role(
        torch.cat([enc, centered[..., -8:].mean(-1, True).asinh(), s.log()], -1)
    )
    peer = m.peer_context(torch.cat([role, h.mean(-1, True).asinh(), s.log()], -1))
    off = ~torch.eye(c, device=h.device, dtype=torch.bool)
    scene = m.scene(m.pool_peers(role, peer, off))
    sw = m.state_update.reshape(4, 5)
    state = scene + (scene @ sw[:, :4].mT + sw[:, 4]).tanh()
    lv = m.level(role)
    level = lv[..., :1] + (lv[..., 1:] * state).sum(-1, True)
    dyn = m.decode(enc).chunk(2, -1)[0]
    prediction = level + s * (dyn - dyn.mean(-1, True))
    if return_state:
        return prediction, state, lv[..., 1:]
    return prediction


def parts(net, x, law):
    n, q, d = likelihoods(net.features(x, law))
    return -n / d, -q / d, (q - n) / d


@torch.no_grad()
def diagnose(inp, seed, init):
    target = inp.name
    path = OUT / "attribution" / target / f"{init}_{seed}"
    if (path / "receipt.json").exists():
        return
    ident = json.loads((inp / "identity.json").read_text())
    net, sha = joint.parent("full", seed, init)
    old, prior = receiver("envelope_full", seed, "source")
    raw = torch.from_numpy(np.load(inp / "numeric.npy")).cuda()
    ofs = torch.arange(-71, 1, device="cuda")
    pp, qp = [ident["panels"][k] for k in ("public", "query")]
    lo, hi = min(pp[0], qp[0]), max(pp[1], qp[1])
    bank = {}
    for a in range(lo, hi, 128):
        b = min(hi, a + 128)
        x = raw[
            torch.arange(a - ident["origin"], b - ident["origin"], device="cuda")[
                :, None
            ]
            + ofs
        ]
        h = x[:, :64].mT
        law = net.law(h)
        n, bg, s = parts(net, x, law)
        reads = {"N": n, "B": bg, "minus_B": -bg, "S": s}
        if init == "source":
            mean = self_mean(old, h)
            if a == lo:
                gold = old.parts(x[:2])[1]
                torch.testing.assert_close(mean[:2], gold, rtol=0.0002, atol=0.0002)
                varied = x[:2].clone()
                varied[:, 64:] += 7
                torch.testing.assert_close(gold, old.parts(varied)[1], rtol=0, atol=0)
            ln, _, ls = parts(net, x, (mean.unsqueeze(2).expand_as(law[0]), *law[1:]))
            reads.update(old_b_N=ln, old_b_S=ls)
        for panel, (i, j) in zip(("public", "query"), (pp, qp)):
            l, r = max(i, a), min(j, b)
            if l < r:
                for k, v in reads.items():
                    bank.setdefault(k + "_" + panel, []).append(
                        v[l - a : r - a].cpu().numpy()
                    )
    arr = {k: np.concatenate(v) for k, v in bank.items()}
    if init == "source":
        src = np.load(
            joint.OUT / "banks" / target / f"full_{seed}_source" / "scores.npz"
        )
        for p in ("public", "query"):
            np.testing.assert_allclose(
                arr["S_" + p], src["Z_" + p], rtol=4e-4, atol=0.003
            )
    path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path / "scores.npz", **arr)
    write(
        path / "receipt.json",
        dict(
            task=target,
            variant="diagnostic_" + init,
            seed=seed,
            parent=sha,
            prior=prior,
            input=ident,
            bank=digest(path / "scores.npz"),
        ),
    )
    print(target, seed, init, flush=True)


if __name__ == "__main__":
    shard, total = map(int, sys.argv[1:3])
    tasks = sorted((ROOT / "inputs").iterdir())
    jobs = [(ROOT / "inputs" / "SWAT", s, "random") for s in SEEDS] + [
        (t, s, "source") for s in SEEDS for t in tasks
    ]
    for args in jobs[shard::total]:
        diagnose(*args)
