"""Frozen conditional normality on public endpoints and disjoint adaptation roles."""

import time
from pathlib import Path
import numpy as np
import torch
from .normal_agreement_batch import (
    local_reconstruction,
    local_fields,
    moments,
    endpoint,
)
from .normal_agreement import (
    coordinates,
    reference,
    fields,
    endpoint as scalar_endpoint,
)
from .local_evidence_source import network
from .local_evidence_target import roles
from .native_v_conditioning import actual_mask_bits, sha
from .normal_agreement_experiment import dump
from .timeradar_history_paper import read

OUT = Path("results/normal_agreement_target_v1")
OLD = Path("results/normal_agreement_v1")
FIT_SHA = "f76b52c787d68a664884077ab5793d825bfe29bd0e01e327710d74d7ecf72952"


def source_model(w):
    assert sha(w / OLD / "normal_fit.json") == FIT_SHA
    return read(w / OLD / "normal_fit.json")


def mask_for(c):
    return torch.as_tensor(actual_mask_bits(c, "cuda"), device="cuda", dtype=torch.bool)


def model(w, state):
    net, parent = network(w, state)
    assert not net.training and not any(p.requires_grad for p in net.parameters())
    if state == "initial":
        assert all(
            torch.count_nonzero(v) == 0
            for v in (
                net.output.weight,
                net.output.bias,
                net.order_offset.weight,
                net.order_offset.bias,
            )
        )
    else:
        assert parent == read(w / OLD / "receipt.json")["parent"]
    return net, parent


@torch.inference_mode()
def pilot(w, task, state, batch):
    start = time.monotonic()
    net, parent = model(w, state)
    x, origin, pub, *_ = roles(w, task)
    cfg = source_model(w)
    dev = torch.as_tensor(x, device="cuda")
    mask = mask_for(x.shape[1])
    theta = torch.tensor([0, *cfg["beta"]], dtype=torch.float64, device="cuda")
    errors = np.zeros(4)
    offs = torch.arange(-611, 1, device="cuda")
    n = 512
    ids = np.linspace(*[pub[0], pub[1] - 1], n, dtype=int)
    tic = time.monotonic()
    for i in range(0, n, batch):
        seq = dev[
            torch.as_tensor(ids[i : i + batch] - origin, device="cuda")[:, None] + offs
        ]
        mu, var = local_reconstruction(
            net, seq, mask, state == "initial", exact_context=task == "SWAT"
        )
        features, _ = local_fields(seq, mu, var)
        score = endpoint(moments(features, cfg), theta, cfg["variance"])
        if i == batch:
            torch.cuda.synchronize()
            warm = time.monotonic()
        if i == 0 or i + batch >= n:
            for j in range(min(3, len(seq))):
                v = seq[j : j + 1]
                copies = net(
                    v[:, :-100], v[:, -100:], history_start=0, current_start=512
                )[0][:, 0].double()
                m = copies.mean(0)[-32:]
                vv = copies.var(0, correction=1)[-32:]
                arr = v[0].double().cpu().numpy()
                f = coordinates(
                    arr[-100:], copies.cpu().numpy(), reference(arr[:-100])
                )[0]
                ss = scalar_endpoint(fields(f, cfg)["joint"])
                errors = np.maximum(
                    errors,
                    [
                        float((mu[j] - m).abs().max()),
                        float((var[j] - vv).abs().max()),
                        np.abs(features[j, :, :, 2].cpu().numpy() - f[:, :, 2]).max(),
                        abs(float(score[j]) - ss),
                    ],
                )
                torch.testing.assert_close(mu[j], m, rtol=5e-4, atol=2e-5)
                torch.testing.assert_close(var[j], vv, rtol=8e-4, atol=2e-5)
                np.testing.assert_allclose(
                    features[j, :, :, 2].cpu(), f[:, :, 2], rtol=1e-6, atol=2e-6
                )
                np.testing.assert_allclose(score[j].cpu(), ss, rtol=5e-4, atol=2e-5)
    torch.cuda.synchronize()
    r = dict(
        task=task,
        state=state,
        parent=parent,
        batch=batch,
        points=n,
        rate=(n - 2 * batch) / (time.monotonic() - warm),
        cold_rate=n / (time.monotonic() - tic),
        seconds=time.monotonic() - start,
        peak_bytes=torch.cuda.max_memory_allocated(),
        max_abs_errors=errors.tolist(),
        checks="mean, variance, historical innovation, joint score",
    )
    dump(w / OUT / f"pilot_{task}_{state}_{batch}.json", r)
    print(r, flush=True)


if __name__ == "__main__":
    import sys

    w = Path.cwd()
    (w / OUT).mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    pilot(w, sys.argv[1], sys.argv[2], int(sys.argv[3]))
