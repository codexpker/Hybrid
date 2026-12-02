"""Small numerical checks on real source arrays. No target labels are loaded."""

import sys
import time
from pathlib import Path

import numpy as np
import torch

from .local_evidence import EvidenceHead, local_inputs
from .local_evidence_source import (
    EDGE,
    OUT,
    edit_set,
    get_source,
    load_head,
    network,
    source_data,
)
from .trajectory_experiment import dump
from .unified_lag_edge_cached import history_slopes


def run(w):
    tic = time.monotonic()
    head, cfg = load_head(w, "full")
    net, _ = network(w, "full")
    assert not any(p.requires_grad for p in net.parameters())
    with np.load(w / EDGE / "plans.npz") as plan:
        keys = plan["select"][:4]
    groups = source_data(w)["select"]
    checks = []
    for key in keys:
        h, x, meta = get_source(groups, key, "cuda")
        views, _, _ = edit_set(x, 2030000)
        s = torch.cat([h, x], 1)
        with torch.no_grad():
            slope = history_slopes(net, h)
            feat = local_inputs(s, slope, cfg["floors"])
            edited = local_inputs(torch.cat([h, views[2]], 1), slope, cfg["floors"])
            for a, b in zip(feat[1:], edited[1:]):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            _, p, _ = head.embed(feat, x.shape[-1])
            _, q, _ = head.embed(edited, x.shape[-1])
            base = torch.log1p(net(h, x, **meta)[1][0] / cfg["aV"])
            z = EvidenceHead().cuda()
            _, zero, _ = z.embed(feat, x.shape[-1])
            assert torch.equal(base + z.delta(zero, cfg["cap"]), base[None])
            assert head.delta(p, cfg["cap"]).abs().max() <= cfg["cap"]
        head.zero_grad(set_to_none=True)
        _, p, _ = head.embed(feat, x.shape[-1])
        head.delta(p, cfg["cap"]).sum().backward()
        norms = {name: float(param.grad.norm()) for name, param in head.named_parameters()}
        assert all(np.isfinite(list(norms.values()))) and norms["encoder.0.weight"] > 0
        assert all(p.grad is None for p in net.parameters())
        checks.append(
            dict(
                key=key.tolist(),
                width=x.shape[-1],
                tokens=feat[0].shape[1],
                base=float(base),
                zero_delta=float(z.delta(zero, cfg["cap"]).detach()),
                selected_delta=float(head.delta(p, cfg["cap"]).detach()),
                past_edges_and_gate_equal=True,
                encoder_gradient_norms=norms,
            )
        )
    dump(
        w / OUT / "checks.json",
        dict(
            plan="first four SOURCE SELECT windows",
            checks=checks,
            frozen_parameters=sum(p.numel() for p in net.parameters()),
            seconds=time.monotonic() - tic,
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(Path(sys.argv[1]).resolve())
