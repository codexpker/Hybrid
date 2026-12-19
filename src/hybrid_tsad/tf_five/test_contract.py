"""Small deterministic integrity checks, independent of study labels and models."""

import unittest
import numpy as np
from .effects import full, factors
from .plan import tests, manifest, PARENTS


class Contract(unittest.TestCase):
    def test_manifest(self):
        tests()
        a = manifest()
        self.assertEqual(sum(t["steps"] for t in a["v9"]), 19200)
        self.assertEqual(sum(t["steps"] for t in a["v10"]), 90000)
        for j in a["roots"]:
            p, k = j["parent"], j["seed"]
            runs = [t for t in a["v10"] if (t["parent"], t["seed"]) == (p, k)]
            self.assertEqual({t["init"] for t in runs}, {f"{p}/{k}/Z"})
            self.assertEqual(len(runs), 3)

    def test_effects(self):
        rng = np.random.default_rng(101)
        x = {
            a: {p: rng.random(1001) for p in (*PARENTS, "off.B", "off.D")}
            for a in "ZSU"
        }
        for h, l in [("B", "A"), ("D", "C")]:
            x["Z"]["off." + h] = x["Z"][l]
        sums, effects, splits = full(x)
        for k in ("U-S", "U-Z"):
            r = k[-1]
            np.testing.assert_allclose(
                effects[k]["I"], factors(x["U"])["I"] - factors(x[r])["I"], atol=1e-12
            )
            for h, l in [("B", "A"), ("D", "C")]:
                q = splits[k][h + l]
                np.testing.assert_allclose(
                    q["score"],
                    x["U"][h] - x["U"]["off." + h] - x[r][h] + x[r]["off." + h],
                    atol=1e-12,
                )
        self.assertEqual(set(sums), set(PARENTS))
        x["Z"]["off.D"] = x["Z"]["B"]
        with self.assertRaises(AssertionError):
            full(x)

    def test_volume(self):
        from .real import compile_kernel, ROOT, counts, order, volume
        from ..native_fraction.measure import volumes

        ROOT.mkdir(exist_ok=True, parents=True)
        compile_kernel()
        y = np.zeros(6138, int)
        for a, b in [
            (0, 13),
            (923, 1100),
            (1113, 1203),
            (1205, 1206),
            (1210, 1211),
            (4055, 4096),
            (6100, 6138),
        ]:
            y[a:b] = 1
        w = counts(6, 91219101)[:9]
        for tied in [True, False]:
            s = np.random.default_rng(12).normal(size=len(y))
            if tied:
                s = s.round()
            result = volume(y, s, w)
            for i, row in enumerate(order(w)):
                j = np.concatenate(
                    [np.arange(t * 1024, min(len(y), (t + 1) * 1024)) for t in row]
                )
                if y[j].sum() == 0:
                    assert np.isnan(result[i]).all()
                else:
                    np.testing.assert_allclose(
                        result[i], volumes(y[j], s[j]), rtol=0, atol=1e-11
                    )

    def test_time_blocks(self):
        from .real import compile_kernel, blocks, counts, ROOT
        from sklearn.metrics import average_precision_score, roc_auc_score
        from ..tf_multiscale.stats import rates

        ROOT.mkdir(exist_ok=True, parents=True)
        compile_kernel()
        rng = np.random.default_rng(18)
        y = rng.random(5180) > 0.83
        s = rng.integers(0, 34, len(y)).astype(float)
        v = blocks(y, s, [9, 14, 18])
        w = counts(6, 91219101)
        for i in [0, 1, 2, 3, 10, 12, 99, 816, 1000]:
            idx = np.repeat(np.arange(len(y)), w[i, np.arange(len(y)) // 1024])
            a, b = y[idx], s[idx]
            r = list(rates(b[~a], b[a], 9).values())
            for cut in [14, 18]:
                r.extend([np.mean(b[~a] > cut), np.mean(b[a] > cut)])
            np.testing.assert_allclose(
                v[i],
                [average_precision_score(a, b), roc_auc_score(a, b), *r],
                rtol=0,
                atol=1e-12,
            )
        y[:] = False
        self.assertTrue(np.isnan(blocks(y, s, [0, 1, 2])).all())


if __name__ == "__main__":
    unittest.main()
