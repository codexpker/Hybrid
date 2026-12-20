"""Compare weighted triplets to materialized, tied observations and sklearn."""

import numpy as np
from sklearn.metrics import roc_auc_score
from .paired import weighted


def test_triplets():
    rng = np.random.default_rng(20261220)
    for n in [1, 14, 19, 20, 47, 283]:
        x = rng.integers(0, 7, (n, 3))
        w = rng.integers(0, 4, (8, n), dtype=np.int32)
        w[0] = 1
        y = weighted(x, w)["both"]
        for i, m in enumerate(w):
            q = np.repeat(x, m, axis=0)
            if not len(q):
                assert np.isnan(y[i]).all()
                continue
            a = q[:, 0]
            b = q[:, 1:].ravel()
            auc = roc_auc_score(np.repeat([0, 1], [len(a), len(b)]), np.r_[a, b])
            cut = np.sort(a)[-1 - len(a) // 20]
            z = np.repeat(a, 2)
            expected = [
                auc,
                (b > cut).mean() if len(a) >= 20 else np.nan,
                (a > cut).mean() if len(a) >= 20 else np.nan,
                ((b > z) + 0.5 * (b == z)).mean(),
                (b == z).mean(),
            ]
            np.testing.assert_allclose(y[i], expected, rtol=0, atol=1e-14)


if __name__ == "__main__":
    test_triplets()
    print("weighted pair and resolution checks passed")
