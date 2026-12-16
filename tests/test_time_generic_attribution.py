"""Targeted tests of matrix identities, time ranges, inference and aggregation."""

import numpy as np
import pandas as pd
import pytest
import torch
from hybrid_tsad.lag_masked.time_generic_attribution import (
    contrasts,
    design,
    score,
    tables,
)
from hybrid_tsad.lag_masked.innovation_model import Joint
from hybrid_tsad.lag_masked.model import evaluation_masks


def test_only_time_base_is_new():
    cells = list(design.cells())
    assert len(cells) == 16 and len({c.endpoint for c in cells}) == 16
    assert [(c.kind, c.rep, c.seed, c.objective) for c in cells if c.new] == [
        ("real", "Time", s, "Base") for s in design.SEEDS
    ] + [("syn", "Time", 2025, "Base")]
    assert (
        design.Cell("real", "FrFT", 2025, "Base").endpoint
        == design.OLD / "real/D/S/final.pt"
    )
    with pytest.raises(AssertionError):
        design.Cell("syn", "FrFT", 2027, "Base")


def test_order_and_interaction():
    a = dict(zip(contrasts.ORDER, [0.51, 0.57, 0.56, 0.54]))
    d = contrasts.effects(a)
    np.testing.assert_allclose(
        [d[c] for c in contrasts.CONTRASTS], [0.06, -0.02, 0.05, -0.03, -0.08]
    )
    x = np.array([[1], [4], [2], [3]])
    v = contrasts.split(x)
    assert v["both"][1] == 2
    np.testing.assert_array_equal(v["EL-EE"][0], [x[0], x[2]])
    np.testing.assert_array_equal(v["LE-LL"][0], [x[1], x[3]])
    z = contrasts.spread([0.1, 0.05, 0.3, 0.05, 0.0, -1.2])
    assert (z["wins"], z["losses"], z["ties"]) == (4, 1, 1)
    assert z["top3"] == pytest.approx(0.9)
    assert np.isnan(contrasts.spread([-1, 0])["top3"])


def test_panels_form_one_contiguous_union():
    a = {"public": (611, 87744), "query": (23115, 87744)}
    assert score.bounds(a, 0, 1) == (611, 87744)
    b = {"public": (611, 87744), "query": (191, 91234)}
    arr = [score.bounds(b, i, 6) for i in range(6)]
    assert arr[0][0] == 191 and arr[-1][-1] == 91234
    assert all(x[1] == y[0] for x, y in zip(arr, arr[1:]))


def test_file_not_segment_mean_and_missing_seed_is_rejected():
    rows = []
    for seed in design.SEEDS:
        for fk, t, v in [
            ("f", "first", 0.1),
            ("f", "second", 0.2),
            ("g", "third", 0.4),
        ]:
            for k, (r, o) in enumerate(contrasts.ORDER):
                kw = {
                    s: v + 0.01 * k + 0.001 * (seed - 2025)
                    for s in tables.M + tables.READ
                }
                rows.append(
                    dict(
                        domain="SKAB",
                        panel="public",
                        file=fk,
                        task=t,
                        lo=200,
                        hi=300,
                        n=100,
                        positives=10,
                        seed=seed,
                        representation=r,
                        objective=o,
                        **kw,
                    )
                )
    result = tables.factors(pd.DataFrame(rows))
    m = result["main"].query("representation=='Time' and objective=='Base'").iloc[0]
    assert m.AP == pytest.approx(0.276)
    assert m.AP_std == pytest.approx(0.001)
    pp = result["paired"].set_index("comparison")
    assert pp.loc["Generic-Time", "AP"] == pytest.approx(0.01)
    assert pp.loc["interaction", "AP"] == pytest.approx(0)
    with pytest.raises(AssertionError):
        tables.factors(pd.DataFrame(rows[:-1]))


@pytest.mark.parametrize("kind", ["C", "D"])
def test_inference_scores_and_identity(tmp_path, kind):
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(87)
        m = Joint(kind).eval()
        with torch.no_grad():
            m.read.output.weight.normal_(0, 0.015)
            m.read.ar.weight.normal_(0, 0.01)
        w = tmp_path / "synthetic.pt"
        x = tmp_path / "windows.npy"
        y = tmp_path / "scores.npz"
        torch.save(dict(model=m.state_dict(), model_type=m.model_type), w)
        a = torch.randn(3, 192, 5)
        np.save(x, a.numpy())
        with pytest.raises(ValueError, match="digest"):
            score.infer(w, "other", x, y, "cpu", 2)
        assert not y.exists()
        score.infer(w, design.digest(w), x, y, "cpu", 2)
        with torch.no_grad():
            reference = torch.stack(
                [
                    m(a, h.expand(len(a), -1, -1), loss=False)["score"]
                    for h in evaluation_masks(5, "cpu")
                ]
            ).mean(0)
            fast = score.fast.predict(m, a)
        with np.load(y, allow_pickle=False) as result:
            assert result["checkpoint"] == design.digest(w)
            np.testing.assert_allclose(
                result["official"], reference, rtol=2e-5, atol=2e-5
            )
            values = np.stack([result[k] for k in ("official", "own", "joint")], 1)
            np.testing.assert_allclose(values, fast, rtol=2e-5, atol=2e-5)
            assert np.any(values[:, 1] != values[:, 2])


def test_level_names_do_not_collide_with_matched_frft_contrasts():
    grid = np.array([0.56, 0.59, 0.58, 0.57])
    raw = np.broadcast_to(grid, (5, 3, 4))
    d = contrasts.aggregate_curves({"one": [raw, raw + 0.02], "two": [raw + 0.05]})
    assert len(d) == 9
    np.testing.assert_allclose(d["level/FrFT-Base"], 0.61)
    np.testing.assert_allclose(d["level/FrFT-Generic"], 0.60)
    np.testing.assert_allclose(d["FrFT-Base"], 0.02)
    np.testing.assert_allclose(d["FrFT-Generic"], -0.02)
    np.testing.assert_allclose(d["interaction"], -0.04)
