"""Dense probability and direct physical-residual gradient checks on source and probe inputs."""

import torch
from .train import batches, normal_groups, write
import numpy as np
from .protected_eval import parent
from .peer_state_run import source_flat
from .peer_state import OUT, COUNT, SPLITS, ARMS, features, distribution
from .peer_state_probe import scores, records, dense_reference
from .normal_evidence import score as nll
from .joint_trajectory import sender, shift4


def main():
    seed = 2025
    parent_model, _ = parent("protected", seed, "source")
    x = next(
        batches(normal_groups("source")["select"], np.random.default_rng(33599), 8)
    )
    f, raw = features(parent_model, x, True)
    rows = []
    for arm in ARMS:
        flat = source_flat(arm, seed, "source")
        w = torch.linspace(-0.05, 0.05, COUNT + 10, device="cuda").requires_grad_()
        parts = f.split(SPLITS, -1)
        stats, co = distribution(f, flat + w[10:], w[:10], arm)
        b, ctr, ix, g, p, e, D, y = raw
        off = co[..., 0, None]
        rdr, rgr = w[8:10].tanh().unbind()
        err = (
            y
            - b
            - off
            - (1 + rdr) * (ctr - b)
            - (1 + rgr) * g[..., None] * shift4(sender(y - b - off, ix))
        )
        q = (err[..., None, :] @ p @ err[..., None])[..., 0, 0]
        direct = torch.stack(
            (
                (q[..., None] * parts[5]).sum(1),
                parts[6].sum(1),
                parts[7][:, 0],
                stats[..., -1],
            ),
            -1,
        )
        nc = nll(stats, w[:3])
        nd = nll(direct, w[:3])
        gc = torch.autograd.grad(nc.mean(), w, retain_graph=True)[0]
        gd = torch.autograd.grad(nd.mean(), w)[0]
        torch.testing.assert_close(nc, nd, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(gc, gd, atol=2e-5, rtol=2e-4)
        assert gc[10:22].abs().sum() > 0 and gc[10:].isfinite().all()
        xx, idx = records(680001, 8, 4, 0.04, "clean")
        rc = idx[:, 4]
        ff, rr = features(parent_model, xx, True)
        joint = scores(ff, rr, rc, flat * 0, w.detach() * 0, arm)
        local, norm = dense_reference(parent_model, xx, rc)
        torch.testing.assert_close(joint[:, 0], local, atol=3e-3, rtol=1e-4)
        torch.testing.assert_close(
            joint[:, 1], -norm / (8 * ff.size(1)), atol=3e-3, rtol=1e-4
        )
        rows.append(
            dict(
                arm=arm,
                max_score=float((nc - nd).detach().abs().max()),
                max_grad=float((gc - gd).abs().max()),
                dense_local_error=float((joint[:, 0] - local).abs().max()),
                dense_joint_error=float(
                    (joint[:, 1] + norm / (8 * ff.size(1))).abs().max()
                ),
            )
        )
    write(OUT / "implementation.json", rows)


if __name__ == "__main__":
    main()
