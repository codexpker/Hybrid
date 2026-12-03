"""Local conditional and whole-system checks of the same deployed distribution."""

import sys
import math
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from .anchored_probe import records
from .operating_probe import regime
from .joint_trajectory import LOG2PI
from .protected_eval import parent

from .peer_state import OUT, ARMS, COUNT, SPLITS, features, distribution
from .peer_state_run import source_flat


def scores(f, raw, rc, flat, v, arm):
    w = v[:10]
    stats, co = distribution(f, flat + v[10:], w, arm)
    b, center, ix, g, p, e, D, y = raw
    res = e - (D * co[..., None]).sum(-2)
    E, det, prior, d = stats.unbind(-1)
    a = math.log(2) * w[:2].tanh()
    lp = (prior + torch.stack((w[2], -w[2])) / 2).log_softmax(-1)
    joint = lp - 0.5 * (E * a.exp() - det - d * a + d * LOG2PI)
    # Block precision and physical gradient for the receiver given all its peers.
    eye = torch.eye(8, device=f.device)
    lag = torch.diag(torch.ones(4, device=f.device), diagonal=-4)
    c = torch.arange(f.shape[1], device=f.device)
    J = (rc[:, None] == c)[..., None, None] * eye - (ix == rc[:, None])[
        ..., None, None
    ] * g[..., None, None] * (1 + w[9].tanh()) * lag
    jt = J.mT @ p
    scale = f.split(SPLITS, -1)[5] * a.exp()
    K = torch.einsum("bcij,bck->bkij", jt @ J, scale).double()
    t = torch.einsum("bci,bck->bki", (jt @ res[..., None])[..., 0], scale).double()
    q = (t[..., None, :] @ torch.linalg.solve(K, t[..., None]))[..., 0, 0]
    local = 0.5 * (q - torch.linalg.slogdet(K).logabsdet + 8 * LOG2PI)
    return torch.stack(
        (
            (joint.log_softmax(-1) + local).logsumexp(-1) / 8,
            -joint.logsumexp(-1) / d[:, 0],
        ),
        -1,
    )


def dense_reference(model, x, rc):
    # Independent joint and peer marginal. Keep all covariance solves in FP64.
    _, _, loc, _, _, p, _, desc = model.structure(x)
    _, _, a, _ = model.dense(x)
    a = a.double()
    logs, lp = model.noise(desc)
    p = p.double()
    cov = torch.cholesky_inverse(torch.linalg.cholesky((p + p.mT) / 2))
    n, c = p.shape[:2]
    y = x[:, 64:].mT.flatten(1).double()
    loc = loc.flatten(1).double()
    mask = torch.arange(8 * c, device=x.device)[None, :] // 8 != rc[:, None]
    values = []
    others = []
    for k in range(2):
        blocks = cov * (-logs[..., k].double()).exp()[..., None, None]
        diag = (
            blocks[:, :, :, None, :]
            * torch.eye(c, device=x.device)[None, :, None, :, None]
        ).reshape(n, 8 * c, 8 * c)
        matrix = a @ diag @ a.mT
        sub = matrix[(mask[:, :, None] & mask[:, None, :])].reshape(
            n, 8 * c - 8, 8 * c - 8
        )

        def logp(r, C):
            chol = torch.linalg.cholesky((C + C.mT) / 2)
            z = torch.linalg.solve_triangular(chol, r[..., None], upper=False)
            return -0.5 * (
                z.square().sum((-2, -1))
                + 2 * chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)
                + r.shape[-1] * LOG2PI
            )

        values.append(lp[:, k] + logp(y - loc, matrix))
        others.append(lp[:, k] + logp((y - loc)[mask].reshape(n, -1), sub))
    normal = torch.stack(values).logsumexp(0)
    return (torch.stack(others).logsumexp(0) - normal) / 8, normal


def read_states(arm, seed, init):
    out = []
    if init == "source":
        out.append(("source", "Z", torch.zeros(10 + COUNT, device="cuda")))
    if arm == "peer":
        for p in sorted(
            (OUT / "banks").glob(f"*/{arm}_{seed}_{init}/displacements.pt")
        ):
            for mode, w in torch.load(
                p, map_location="cuda", weights_only=True
            ).items():
                if mode != "Z":
                    out.append((p.parent.parent.name, mode, w))
        expected = 115 if init == "source" else 12  # 30*(U,replay,N) + 12*(F,support)
        assert len(out) == expected, len(out)
    return out


@torch.no_grad()
def run(seed, init):
    model, _ = parent("protected", seed, init)
    rows = []
    checks = []
    for arm in ARMS if init == "source" else ("peer",):
        states = read_states(arm, seed, init)
        fl = source_flat(arm, seed, init)
        x, ids = records(680001, 8, 4, 0.04, "clean")
        idx = torch.arange(len(x), device=x.device)
        rc = ids[:, 4]
        f, raw = features(model, x, True)
        z = torch.zeros(10 + COUNT, device="cuda")
        s0 = scores(f, raw, rc, fl * 0, z, arm)
        loc, n = dense_reference(model, x, rc)
        torch.testing.assert_close(s0[:, 0], loc, atol=0.003, rtol=1e-4)
        torch.testing.assert_close(
            s0[:, 1], -n / (8 * f.size(1)), atol=0.003, rtol=1e-4
        )
        # Inspect the receiver's own protected reference before/after a past-only shift.
        shifted = x.clone()
        shifted[idx, :64, rc] += 1
        sh, rs = features(model, shifted, True)
        hidden = x.clone()
        hidden[idx, 64:, rc] += 3
        fh, rh = features(model, hidden, True)
        for task, mode, w in states:

            def ref(ff, rr):
                co = distribution(ff, fl + w[10:], w[:10], arm)[1]
                return rr[0][idx, rc] + co[idx, rc, :1]

            shift = float((ref(f, raw) - ref(sh, rs)).abs().max())
            hide = float((ref(f, raw) - ref(fh, rh)).abs().max())
            assert shift < 2e-4 and hide == 0, (shift, hide)
            checks.append(
                dict(
                    task=task,
                    mode=mode,
                    seed=seed,
                    init=init,
                    arm=arm,
                    level_shift=shift,
                    hidden=hide,
                    dense_local_error=float((s0[:, 0] - loc).abs().max()),
                    dense_system_error=float(
                        (s0[:, 1] + n / (8 * f.size(1))).abs().max()
                    ),
                )
            )
        for bank, start, ps in (
            ("archived", 680001, 721031),
            ("new_draw", 848021, 948031),
        ):
            plat, receivers = regime(ps, 96)
            for lag, noise, end, platform in [
                (lag, noise, 191, False) for lag in (4, 8, 16) for noise in (0.04, 0.4)
            ] + [(8, 0.1, i, True) for i in (120, 191)]:
                arr = {}
                for view in (
                    ("clean", "propagated", "violation")
                    if platform
                    else ("clean", "propagated", "delay", "weak")
                ):
                    if platform:
                        x, rc = plat[view][:, end - 71 : end + 1], receivers
                    else:
                        x, ids = records(start, 96, lag, noise, view)
                        rc = ids[:, 4]
                    f, raw = features(model, x, True)
                    ww = torch.stack([s[-1] for s in states])
                    arr[view] = (
                        torch.cat(
                            [
                                torch.vmap(lambda w: scores(f, raw, rc, fl, w, arm))(v)
                                for v in ww.split(6)
                            ]
                        )
                        .cpu()
                        .numpy()
                    )
                for pos, neg in (
                    (("violation", "propagated"), ("propagated", "clean"))
                    if platform
                    else (("delay", "propagated"), ("weak", "clean"))
                ):
                    v = arr[pos]
                    n = v.shape[1]
                    rank = rankdata(np.concatenate([v, arr[neg]], axis=1), axis=1)
                    auc = (rank[:, :n].sum(1) - n * (n + 1) / 2) / n**2
                    for (task, mode, _), (loc, sys_auc) in zip(states, auc):
                        rows.append(
                            dict(
                                arm=arm,
                                seed=seed,
                                init=init,
                                task=task,
                                mode=mode,
                                bank=bank,
                                lag=lag,
                                noise=noise,
                                end=end,
                                contrast=pos + "-" + neg,
                                n=n,
                                local_auc=loc,
                                system_auc=sys_auc,
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / f"mechanism_{seed}_{init}.csv.gz", index=False)
    pd.DataFrame(checks).to_csv(OUT / f"check_{seed}_{init}.csv", index=False)


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
