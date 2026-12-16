"""Information isolation and last-patch parity for the zero-order Time path."""

import torch
from hybrid_tsad.lag_masked.innovation_model import Joint
from hybrid_tsad.lag_masked.model import evaluation_masks
from hybrid_tsad.lag_masked.time_visibility.path import check
from hybrid_tsad.lag_masked.time_visibility.score import evidence, exact


def test_receiver_split_gradients_and_endpoint():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2025)
        m = Joint("C").eval()
        x = torch.randn(2, 192, 4)
        masks = evaluation_masks(4, "cpu")
        with torch.no_grad():
            m.read.output.weight.normal_(0, 0.02)
        receipt = check(m, x, masks[0].expand(2, -1, -1))
        assert receipt["hidden"] == 0 and receipt["relative"] < 1e-4
        with torch.no_grad():
            masked, opened = [evidence(m, x, masks, mode) for mode in (False, True)]
            for mode, y in enumerate((masked, opened)):
                torch.testing.assert_close(
                    y, exact(m, x, masks, bool(mode)), atol=2e-5, rtol=2e-5
                )
            torch.testing.assert_close(masked[:, [1, 3]], opened[:, [1, 3]])
            assert not torch.allclose(masked[:, 0], opened[:, 0])
