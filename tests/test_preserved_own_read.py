"""A small CPU check for the update boundary, including the frozen patch projection."""

from copy import deepcopy
import torch
from hybrid_tsad.lag_masked.innovation_model import Joint
from hybrid_tsad.lag_masked.model import evaluation_masks
from hybrid_tsad.lag_masked.time_visibility.path import opened
from hybrid_tsad.lag_masked.preserved_own_read.design import active
from hybrid_tsad.lag_masked.time_visibility.score import (
    last_patch,
    cache_last,
    evidence,
)


def functions(net, x):
    with torch.no_grad():
        scores = evidence(net, x, evaluation_masks(5, "cpu"), True)
        return scores[:, 1], scores[:, 0]


def signature(net, arm):
    return {
        k: v.clone()
        for k, v in net.state_dict().items()
        if k not in dict(net.named_parameters()) or not active(k, arm)
    }


def grads(m):
    return torch.cat(
        [p.grad.flatten() for k, p in m.named_parameters() if active(k, "DN-Read")]
    )


def predict(m, z, h):
    return last_patch(m, z, h, cache_last(m, z))


def loss(pred, x):
    return (pred - x.mT[..., -16:]).square().mean()


def test_same_gradient_and_preserved_own():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(96)
        allnet = Joint("C").eval()
        torch.nn.init.normal_(allnet.read.output.weight, std=0.03)
        net = deepcopy(allnet)
        for arm, m in zip(("DN-All", "DN-Read"), (allnet, net), strict=True):
            for k, p in m.named_parameters():
                p.requires_grad_(active(k, arm))
            assert not any(p.requires_grad for p in m.read.order.parameters())
        params = [p for p in net.parameters() if p.requires_grad]
        assert (
            sum(p.numel() for p in params) == 8345
            and not net.read.ar.weight.requires_grad
        )
        before = signature(net, "DN-Read")
        x = torch.randn(4, 192, 5)
        mask = evaluation_masks(5, "cpu")[2].expand(len(x), -1, -1)
        z = x.clone()
        z[:, :, 1] += torch.randn_like(z[:, :, 1])
        old = functions(net, x)
        opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4)
        for objective in ["contrast", "loss", "denoise"]:
            gradients = []
            for m in [allnet, net]:
                m.zero_grad(set_to_none=True)
                value = (
                    loss(predict(m, z, mask), x)
                    if objective == "denoise"
                    else opened(m, x, mask, True)[objective]
                )
                value.backward()
                assert all(
                    p.grad is None for p in m.parameters() if not p.requires_grad
                )
                gradients.append(grads(m))
            torch.testing.assert_close(*gradients, rtol=1e-4, atol=1e-5)
            assert gradients[1].norm() > 0
        opt.step()
        new = functions(net, x)
        for k, v in signature(net, "DN-Read").items():
            assert torch.equal(before[k], v)
        for a, b in zip(old[:-1], new[:-1], strict=True):
            assert torch.equal(a, b)
        assert not torch.equal(old[-1], new[-1])
