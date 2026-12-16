"""Numerical controls for the near-time correspondence experiment."""

import numpy as np
import pytest
import torch
from torch.nn.functional import softplus
from hybrid_tsad.lag_masked.balanced_interaction import (
    design as d,
    objective as o,
    quartets as q,
)


def test_schedules_and_endpoints():
    all_cells = list(d.cells())
    assert len(all_cells) == len(set(c.endpoint for c in all_cells)) == 12
    assert len(set(c.parent["sha256"] for c in all_cells)) == 4
    for c in all_cells:
        assert c.parent["model_type"] == "innovation_C"
        assert str(c.seed) in c.parent["path"]
    streams = set()
    for role in q.ROLES:
        for src in range(3):
            sh, sam, offset, layer = q.schedule(role, src)
            streams.update([sh, sam])
            assert sorted(set(offset)) == d.CFG["offsets"][role]
            if role == "fit":
                assert np.unique(offset, return_counts=True)[1].tolist() == [
                    1334,
                    1333,
                    1333,
                ]
            else:
                assert all(
                    ((offset == lag) & (layer == k)).sum() == 20
                    for lag in d.CFG["offsets"][role]
                    for k in range(6)
                )
            np.testing.assert_array_equal(offset, q.schedule(role, src)[2])
    assert len(streams) == 18


def test_pair_and_interaction_against_scalar_loops():
    x = torch.tensor(
        [[0.01, 0.95, 0.07, 0.97], [0.5, 0.5, 0.3, 0.3]],
        dtype=torch.double,
        requires_grad=True,
    )
    p, i = [o.loss(x, 0.21, arm) for arm in ("Pair", "Interaction")]
    pairs = torch.stack(
        [
            torch.stack(
                [softplus(1 + (row[j] - row[k]) / 0.21) for j in (0, 1) for k in (2, 3)]
            ).mean()
            for row in x
        ]
    )
    interactions = torch.stack(
        [softplus(1 - (el + le - ee - ll) / 0.42) for ee, ll, el, le in x]
    )
    torch.testing.assert_close(p, pairs)
    torch.testing.assert_close(i, interactions)
    assert p[0] > i[0] and torch.isclose(p[1], i[1])
    for a, b in [(p, pairs), (i, interactions)]:
        g, h = [torch.autograd.grad(z.sum(), x, retain_graph=True)[0] for z in (a, b)]
        torch.testing.assert_close(g, h)
        # Averaging is internal to each quartet. A missing or outlying second group cannot alter the first one.
        assert torch.autograd.grad(a[0], x, retain_graph=True)[0][1].abs().sum() == 0
    assert o.additive_check()["pair_grad"] > 0


@pytest.mark.parametrize("c", [8, 52, 79])
def test_only_current_joint_visible_support(c):
    w = np.random.default_rng(c).normal(size=(2, 192, c))
    i = c // 2
    w[:, :, i] = 0.8 * w[:, :, 0]
    for g in range(5):
        k = q.witness(w, g, i)
        v = q.masks(c)[g] != q.masks(c)[g, i, -1]
        assert not v[i, -1]
        z = w.copy()
        z[:, ~v.T] = 1e6
        z[:, 160:] = -1e8
        assert q.witness(z, g, i) == k
        assert k is not None
        sender, lag, n, *r = k
        assert sender != i and lag in d.CFG["lag"]
        t = np.arange(lag, 160)
        valid = t[v[i, t] & v[sender, t - lag]]
        assert len(valid) == n >= 16
        rho = [np.corrcoef(row[valid, i], row[valid - lag, sender])[0, 1] for row in w]
        np.testing.assert_allclose(r, rho, atol=1e-11)
        assert min(abs(z) for z in rho) >= 0.3 and np.prod(rho) > 0
    assert q.witness(np.zeros_like(w), 0, i) is None
    data = q.quartet(w, i)
    for c1 in range(c):
        np.testing.assert_array_equal(
            data[2:, :, c1], w[:: -1 if c1 == i else 1, :, c1]
        )


def test_full_inference_entry_and_checkpoint_integrity(tmp_path):
    from hybrid_tsad.lag_masked.innovation_model import Joint
    from hybrid_tsad.lag_masked.model import evaluation_masks
    from hybrid_tsad.lag_masked.balanced_interaction.score import infer, digest

    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(17)
        m = Joint("C").eval()
        x = torch.randn(3, 192, 8)
        weight = tmp_path / "test.pt"
        torch.save(
            dict(
                model_type="innovation_C",
                model=m.state_dict(),
                step=2000,
                objective="Normal",
            ),
            weight,
        )
        inp = tmp_path / "x.npy"
        out = tmp_path / "out.npz"
        np.save(inp, x.numpy())
        with pytest.raises(ValueError, match="digest"):
            infer(weight, "bad", inp, out)
        infer(weight, digest(weight), inp, out, batch=2)
        expected = torch.stack(
            [
                m(x, h[None].expand(3, -1, -1), loss=False)["score"]
                for h in evaluation_masks(8)
            ]
        ).mean(0)
        with np.load(out) as data:
            np.testing.assert_allclose(
                data["official"], expected.numpy(), atol=2e-5, rtol=2e-5
            )
            assert data["checkpoint"] == digest(weight)
        with pytest.raises(FileExistsError):
            infer(weight, digest(weight), inp, out)


def test_both_directions_and_backgrounds():
    from hybrid_tsad.lag_masked.balanced_interaction.proxy import statistics

    # Each group's average gap is positive. The LE shift loses in every group.
    values = np.array([[0.0, 1.0, 2.0, 0.0], [100.0, 101.0, 102.0, 100.0]])
    overall, el, le = statistics(values)
    assert overall["win"] == el["win"] == 1 and le["win"] == overall["both_win"] == 0
    assert overall["opposed"] == 1 and overall["auc"] < 1
    assert overall["mean"] == 0.5 and el["mean"] == 2 and le["mean"] == -1


def test_differences_follow_the_seed_and_file():
    import pandas as pd
    from hybrid_tsad.lag_masked.balanced_interaction.tables import paired

    frame = pd.DataFrame(
        [
            dict(file=k, seed=s, arm=a, score=10 * i + 100 * s + (0.01 + s - 0.5) * j)
            for i, k in enumerate(["x", "y"])
            for s in range(3)
            for j, a in enumerate(d.ARMS)
        ]
    )
    f = frame.sample(frac=1, random_state=42)
    result = paired(f, ["file", "seed"], ["score"])
    assert len(result) == 18
    x = result.loc[result.comparison == "Interaction-Normal"]
    np.testing.assert_allclose(x.score.to_numpy(), 2 * (x.seed.to_numpy() - 0.49))
    with pytest.raises(AssertionError):
        paired(f.iloc[1:], ["file", "seed"], ["score"])
