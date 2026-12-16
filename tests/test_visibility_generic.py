"""Score and gradient wiring on edited pairs. No training data required."""

import torch
from torch.nn import functional as F
from hybrid_tsad.lag_masked.innovation_model import Joint
from hybrid_tsad.lag_masked.model import evaluation_masks
from hybrid_tsad.lag_masked.time_visibility.path import opened
from hybrid_tsad.lag_masked.time_visibility.score import last, cache_last
from hybrid_tsad.lag_masked.visibility_generic.design import contrasts


def test_generic_edited_views_and_gradients():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(22177)
        m = Joint("C").eval()
        with torch.no_grad():
            m.read.output.weight.normal_(0, 0.03)
        base = torch.randn(4, 192, 5)
        edit = base.clone()
        edit[:, :, 1] += torch.randn_like(edit[:, :, 1])
        z = torch.cat((base, edit))
        masks = evaluation_masks(5, "cpu")

        def gradients(use_fast):
            m.zero_grad(set_to_none=True)
            scores = []
            for mask in masks:
                h = mask.expand(8, -1, -1)
                if use_fast:
                    s = last(m, z, h, cache_last(m, z))[0]
                else:
                    s = opened(m, z, h)["score"]
                scores.append(s.detach())
                a, b = s.chunk(2)
                F.softplus(1 + (a[:, None] - b[None, :]) / 0.08).mean().backward()
            return torch.stack(scores), {
                k: v.grad.clone() for k, v in m.named_parameters() if v.grad is not None
            }

        x, g = gradients(False)
        y, k = gradients(True)
        torch.testing.assert_close(x, y, atol=2e-5, rtol=2e-5)
        assert g.keys() == k.keys()
        for key in g:
            torch.testing.assert_close(g[key], k[key], atol=2e-5, rtol=1e-4)
        with torch.no_grad():
            assert not torch.allclose(x.mean(0), m.score(z))
        assert sum(v.norm() for key, v in g.items() if key.startswith("read.")) > 0


def test_difference_in_differences():
    p = contrasts({"M-N": 1.0, "O-N": 3.0, "M-G": 4.0, "O-G": 8.0})
    assert p["I"] == 2 == p["O-G-M-G"] - p["O-N-M-N"]
