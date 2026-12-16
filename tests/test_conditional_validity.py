"""Numerical invariants of the paired analysis. No private data, labels or fitted models."""

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from hybrid_tsad.lag_masked.conditional_validity.common import mean_event, win
from hybrid_tsad.lag_masked.conditional_validity.endpoint import parts, split
from hybrid_tsad.lag_masked.conditional_validity.extract import holdout_views
from hybrid_tsad.lag_masked.conditional_validity.match import (
    allowed,
    covariates,
    nearest,
)
from hybrid_tsad.lag_masked.conditional_validity.mechanism import unit
from hybrid_tsad.lag_masked.conditional_validity.rank_uncertainty import scores
from hybrid_tsad.lag_masked.conditional_validity.real import ranks
from hybrid_tsad.lag_masked.conditional_validity.statistics import auc, exp_draw
from hybrid_tsad.lag_masked.relation_evidence import feature


def test_caliper_overlap_and_lexicographic_ties():
    z = np.full((1700, 2), 10.0)
    case = np.array([400, 800, 1200, 1600])
    z[case] = 0.0
    ctl = np.array([10, 11, 12, 13, 399, 608, 992, 1199])
    z[ctl] = np.array(
        [
            [0.5, 0.5],
            [0.5, 0],
            [0, 0.5],
            [0.8, 0],
            [0.0, 0.0],
            [0.09, 0.10],
            [0.08, 0.10],
            [0.06, 0.06],
        ]
    )
    j, d = nearest(z, case, ctl, np.ones(2))
    # At 400 the zero-distance match at 399 is inadmissible.
    np.testing.assert_array_equal(j, [1199, 399, 399, 399])
    assert d[0] == 0.06
    j, d = nearest(z, case[1:2], ctl[5:7], np.ones(2))
    assert j[0] == 992 and d[0] == 0.10
    j, _ = nearest(z, case[:1], ctl[:5], np.ones(2))
    assert j[0] == 11
    j, _ = nearest(z, case[:1], ctl[3:5], np.ones(2))
    assert j[0] == -1


def test_fixed_footprint_and_permutation():
    y = np.zeros(402, dtype=int)
    y[5] = 1
    assert allowed(y, np.array([196, 197, 201])).tolist() == [False, True, True]
    x = np.random.default_rng(3).normal(size=(400, 7))
    z = covariates(x, np.arange(191, 280))
    x[280:] += 200.0
    np.testing.assert_allclose(
        covariates(x[:, ::-1], np.arange(191, 280)), z, rtol=1.0e-10
    )


def test_tie_split_and_event_equalization():
    e = np.array([1, 1, 1, 7])
    p = np.array([1.0, 2.0, 3.0, 1.0])
    n = np.array([1.0, 1.0, 2.0, 4.0])
    w = np.array([1 / 3, 1 / 3, 1 / 3, 1.0])
    assert mean_event(win(p - n), e).mean() == (2.5 / 3) / 2
    y = np.r_[np.ones(4), np.zeros(4)]
    ref = roc_auc_score(y, np.r_[p, n], sample_weight=np.r_[w, w])
    np.testing.assert_allclose(auc(p, n, w, w), ref)
    draws = np.array([w, [0.5, 0.1, 0.7, 0.9]])
    np.testing.assert_allclose(scores(p, n, [draws]), [auc(p, n, k, k) for k in draws])
    pp = np.stack([p, n], 1)
    np.testing.assert_allclose(
        scores(pp, n, [draws]), [auc(pp, n, k.repeat(2), k) for k in draws]
    )
    assert abs(auc(p, n, w, w) - np.average(win(p - n), weights=w)) > 0.01


def test_event_precision_identity_even_at_ties():
    y = np.array([0, 1, 1, 0, 0, 1])
    x = np.array([1.0, 1.0, 1.0, 0.0, 0.5, 0.5])
    hits = np.flatnonzero(y)
    precision, rank, _ = ranks(x, hits, np.flatnonzero(y == 0))
    np.testing.assert_allclose(precision.mean(), average_precision_score(y, x))
    np.testing.assert_allclose(rank.mean(), roc_auc_score(y, x))


def test_block_resampling_collapses_duplicated_windows():
    x = np.array([[1.0, -2.0], [3.0, -7.0], [4.0, -3.0], [5.0, -8.0]])
    ev = np.array([1, 1, 2, 2])
    block = np.array([1, 3, 1, 3])
    a, tiny = exp_draw(x, block, "data", ev)
    b, _ = exp_draw(x.repeat(4, axis=0), block.repeat(4), "data", ev.repeat(4))
    assert not tiny
    np.testing.assert_allclose(a, b)
    _, tiny = exp_draw(x, block, "data", np.zeros_like(ev))
    assert tiny


def test_paired_interaction_is_not_unpaired_auc():
    x = np.repeat(
        np.array([[0.0, 99.0], [2.0, 101.0], [2.0, 101.0], [4.0, 103.0]])[..., None],
        21,
        axis=-1,
    )
    d, v, a = unit(x, [2, 3], [0, 1])
    np.testing.assert_allclose(d, 2.0)
    np.testing.assert_allclose(v, 1.0)
    assert np.all(a < 1.0)


def test_endpoint_and_proxy_identities_include_invalid_rows():
    gen = torch.Generator().manual_seed(47)
    x = torch.randn(5, 192, 8, generator=gen)
    x[0] = 0.0
    x[1, :, -1] = x[1, :, 0]
    x[1, -8:, -1] += 20
    views, diagnostic = holdout_views(x)
    paired = feature(x, pair=True)
    torch.testing.assert_close(views.mean(2).square().mean(2).sqrt(), paired)
    assert np.max(abs(diagnostic[..., 3])) < 1.0e-9
    assert np.max(abs(diagnostic[..., 4] - diagnostic[..., 5])) < 1.0e-9
    v, anchor = parts(x)
    np.testing.assert_allclose(views[:, 0, :, :, 0].numpy(), v, atol=2.0e-6)
    split_result = split(v, anchor, np.arange(4), np.array([0, 2, 3, 4]))
    np.testing.assert_allclose(
        split_result[:, 0], split_result[:, 1] + split_result[:, 2], atol=1.0e-10
    )
    assert not split_result[0].any()
