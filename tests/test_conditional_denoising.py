"""All five masks, same edited inputs, no source data or optimizer required."""

import torch
from hybrid_tsad.lag_masked.innovation_model import Joint
from hybrid_tsad.lag_masked.model import evaluation_masks
from hybrid_tsad.lag_masked.time_visibility.path import opened
from hybrid_tsad.lag_masked.time_visibility.score import cache_last, last, last_patch


def test_clean_supervision_and_isolation():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(8154)
        net = Joint("C").eval()
        with torch.no_grad():
            net.read.output.weight.normal_(0, 0.03)
        x = torch.randn(4, 192, 5)
        z = x.clone()
        z[:, :, 0] += torch.randn_like(x[:, :, 0])
        target = x.mT[..., -16:]
        for group in evaluation_masks(5, "cpu"):
            h = group.expand(4, -1, -1)
            cache = cache_last(net, z)
            pred = last_patch(net, z, h, cache)
            s, _, endpoint = last(net, z, h, cache)
            ref = opened(net, z, h)
            y = ref["reconstruction"][:, :, -1]
            torch.testing.assert_close(pred, y, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(pred[..., -1], endpoint)
            torch.testing.assert_close(s, ref["score"], atol=2e-5, rtol=2e-5)

            def grads(p):
                return torch.autograd.grad(
                    (p - target).square().mean(),
                    tuple(net.parameters()),
                    allow_unused=True,
                )

            for a, b in zip(grads(y), grads(pred), strict=True):
                torch.testing.assert_close(a, b, rtol=1e-4, atol=2e-5)
            with torch.no_grad():
                z2 = z.clone()
                z2[:, -16:, 0] += 4
                p2 = last_patch(net, z2, h, cache_last(net, z2))
                torch.testing.assert_close(p2[:, 0], pred[:, 0], rtol=0, atol=1e-6)
                assert not torch.allclose(p2[:, 1:], pred[:, 1:])
