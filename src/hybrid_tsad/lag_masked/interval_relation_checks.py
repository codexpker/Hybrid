"""Check mask isolation, oracle indexing and the per-view linear estimator on validation only."""

import numpy as np
import torch
from .interval_relation_bank import (
    regression,
    reference,
    evaluation_masks,
    sample,
    STRATA,
    LAGS,
    setup,
)


def test():
    setup(2025)
    bits = evaluation_masks(8, "cuda").repeat_interleave(16, dim=-1)
    for k, (lag, _) in enumerate(STRATA):
        x, o = sample("select", k)
        t = torch.tensor(x[:16], device="cuda", dtype=torch.float32).mT
        order = torch.tensor(o[:16], device="cuda")
        hat, idx, active, slope = regression(t, bits)
        ref = reference(t, order, bits, lag)
        assert torch.isfinite(hat).all()
        for view in (bits[0], ~bits[0]):
            changed = t.masked_fill(view, 123.0)
            assert torch.equal(
                regression(changed, bits)[0][:, 0, view], hat[:, 0, view]
            )
            assert torch.equal(
                reference(changed, order, bits, lag)[:, 0, view], ref[:, 0, view]
            )
        for i in range(4):
            for d, f in zip(o[i, :4], o[i, 4:]):
                seen = bits[:, d, :-lag] != bits[:, f, lag:]
                assert (ref[i, :, f, :lag] == 0).all()
                assert (ref[i, :, d] == 0).all()
                assert torch.equal(ref[i, :, f, lag:], seen * 0.8 * t[i, d, :-lag])
            for j in range(8):
                for m in range(5):
                    b = bits[m].cpu().numpy()
                    hidden = b == b[j, -1]
                    candidates = []
                    for ell in LAGS:
                        pos = np.arange(ell, 192)
                        for d in range(8):
                            good = pos[~hidden[j, pos] & ~hidden[d, pos - ell]]
                            if d == j or len(good) < 16:
                                continue
                            a = x[i, good - ell, d]
                            y = x[i, good, j]
                            gain = np.cov(a, y)[0, 1] / a.var(ddof=1)
                            corr = np.corrcoef(a, y)[0, 1]
                            z = np.sqrt(len(a) - 3) * np.arctanh(abs(corr))
                            val = (
                                0
                                if hidden[d, 191 - ell]
                                else (x[i, 191 - ell, d] - a.mean()) * gain + y.mean()
                            )
                            candidates.append((z, val, gain))
                    z, val, gain = max(candidates, default=(0, 0, 0))
                    assert (
                        abs(hat[i, m, j, -1].item() - (val if z >= 4 else 0)) < 1.0e-4
                    )
                    assert bool(active[i, m, j, -1]) == (z >= 4)
    print("Independent regression, oracle and complementary visibility checks passed.")


if __name__ == "__main__":
    test()
