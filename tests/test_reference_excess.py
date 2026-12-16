"""Small deterministic checks of the preregistered local transformation."""

import numpy as np
import torch
from hybrid_tsad.lag_masked.reference_excess.score import (
    coordinates,
    feature,
    reduce_views,
    combined,
)
from hybrid_tsad.lag_masked.reference_excess.common import weights, cut
from hybrid_tsad.lag_masked.relation_evidence import feature as old
from hybrid_tsad.lag_masked.conditional_validity.endpoint import parts


def calc(y, x, rho=0.5, support=True):
    u = torch.as_tensor([y], dtype=torch.float64).expand(1, 16)
    v = torch.as_tensor([x], dtype=torch.float64).expand(1, 16)
    ok = torch.full((1, 16), support)
    a = torch.tensor([0.0], dtype=u.dtype)
    return coordinates(u, v, ok, a, a + 1, a, a + 1, a + rho)


def test_algebra():
    for y, x, expect in (
        (2, 2, 0),
        (0, 2, 0.5),
        (-2, 2, 0.5),
        (2, 0, 0),
        (0, 0, 0),
        (30, -10, 0),
    ):
        r = calc(y, x)
        assert r["new"][0, 0] == expect
        assert r["new"][0, 1] == expect
        assert r["new"][0, 2] == 4 * expect
        assert not r["new"][0, 3]
    for u in [calc(0, 2, support=False), calc(0, 2, rho=0), calc(12, 0)]:
        assert not u["new"].any()
    a, b = calc(2, 1.5), calc(2, 0.5)
    assert a["delta"][0, 0] == -1.5 and b["delta"][0, 0] == -0.5
    assert a["new"][0, 0] == b["new"][0, 0] == 0


def test_selected_edge_equivalence_and_support():
    from hybrid_tsad.lag_masked.model import LAGS, evaluation_masks

    x = torch.randn((7, 192, 8), generator=torch.Generator().manual_seed(23701))
    d, trace = {}, {}
    expected = old(x, trace=trace)
    result = feature(x, d)
    torch.testing.assert_close(d["old"], trace["views"], atol=1e-6, rtol=1e-6)
    assert torch.equal(d["edge"], trace["candidate"])
    actual, anchor = parts(x)
    np.testing.assert_allclose(anchor, d["reference"][..., 0].numpy(), atol=1e-6)
    assert (result <= expected + 1e-6).all()
    assert (d["new"] >= 0).all() and (d["new"] <= d["old"] + 1e-6).all()
    assert torch.equal(d["new"], d["rho2"] * d["positive"])
    assert torch.equal(d["positive"], d["delta"].clamp_min(0))
    assert torch.equal(result, reduce_views(d["new"])[1])
    assert torch.count_nonzero(feature(torch.ones_like(x))) == 0
    # Independent enumeration of J, including offsets outside the window.
    varied = False
    for group, h in enumerate(evaluation_masks(8)):
        for receiver in range(8):
            a = h if h[receiver, -1] else ~h
            valid = (~a).repeat_interleave(16, dim=-1)
            key = (0, group, receiver)
            j = int(d["edge"][key])
            s, lag = divmod(j, len(LAGS))
            t = torch.arange(LAGS[lag], 160)
            t = t[valid[receiver, t] & valid[s, t - LAGS[lag]]]
            assert s != receiver and len(t) == d["count"][key]
            ys = x[0, t, receiver]
            all_y = x[0, :160, receiver][valid[receiver, :160]]
            torch.testing.assert_close(ys.mean(), d["mu"][key])
            sx = x[0, t - LAGS[lag], s]
            torch.testing.assert_close(
                ys.mean(), d["intercept"][key] + d["beta"][key] * sx.mean()
            )
            sd = (all_y.var(correction=0) * (1 - d["rho2"][key][0]) + 0.05**2).sqrt()
            torch.testing.assert_close(sd, d["sd"][key])
            varied |= abs(float(ys.mean() - all_y.mean())) > 0.01
            if d["support"][key][-1]:
                r = (x[0, -1, receiver] - ys.mean()) / sd
                z = d["beta"][key] * (x[0, -1 - LAGS[lag], s] - sx.mean()) / sd
                if max(abs(r - z), abs(r)) < 8:
                    torch.testing.assert_close(
                        d["new"][key][0],
                        d["rho2"][key][0] * ((r - z).abs() - r.abs()).relu(),
                    )
    assert varied
    x[:, 176:] += 5
    new = {}
    feature(x, new)
    for k in ["mu", "edge", "count", "beta", "sd", "intercept", "support", "rho2"]:
        assert torch.equal(d[k], new[k])


def test_order_and_floor():
    raw = torch.tensor([2.0, -2.0, 1.0, -3.0, 0.0]).reshape(1, 5, 1, 1)
    z = raw.relu().expand(1, 5, 2, 4).clone()
    z[:, :, 1] = 0
    local, system = reduce_views(z)
    assert local[0, 0, 0] == 0.6 and raw.mean().relu() == 0
    assert abs(float(system[0, 0]) - 0.6 / np.sqrt(2)) < 1e-6
    w = weights(np.arange(512.0), "Excess", np.zeros((2000, 16, 4)))
    assert all(w["floor"]) and w["degenerate"] and w["scaled_iqr"] == 0
    assert cut(np.arange(510)) == 485
    assert np.all(combined(np.arange(5), np.zeros((5, 4)), w) == np.arange(5))


def test_weighted_full_ap_and_ties():
    from hybrid_tsad.lag_masked.reference_excess.uncertainty import weighted_ap
    from sklearn.metrics import average_precision_score

    y = np.array([1, 0, 1, 0, 0, 1, 1, 0])
    pos = y > 0
    score = np.array([1.0, 1.0, 1.0, 0.0, 4.0, 8.0, 8.0, 8.0])
    codes = np.array([0, 3, 1, 3, 4, 2, 2, 4])
    w = np.random.default_rng(55).exponential(size=(30, 5))
    res = weighted_ap(score[pos], score[~pos], codes[pos], codes[~pos], w)
    np.testing.assert_allclose(
        res,
        [average_precision_score(y, score, sample_weight=x[codes]) for x in w],
        atol=1e-14,
    )


def test_absolute_time_axis_and_no_clean_support():
    from hybrid_tsad.lag_masked.reference_excess.real import clean_and_large

    origin = 700
    values = np.arange(221.0, dtype=float)[:, None]
    y = np.zeros(origin + len(values), bool)
    y[origin + 11] = True
    panels = clean_and_large((values, origin), y, origin + 191, len(y))
    raw = clean_and_large((values, 0), y[origin:], 191, len(values))
    assert panels[2] == raw[2]
    np.testing.assert_array_equal(panels[0], np.arange(12, 30))
    for a, b in zip(panels[:2], raw[:2]):
        np.testing.assert_array_equal(a, b)
    y[origin + 100 :] = True
    clean, high, q = clean_and_large((values, origin), y, origin + 191, len(y))
    assert len(clean) == len(high) == 0 and np.isnan(q)


def test_erased_contrast_is_not_an_rms_of_signed_values():
    from hybrid_tsad.lag_masked.reference_excess.matched import decomposition

    case, normal = calc(2, 0.5), calc(2, 1.5)
    pair = {
        k: torch.stack((case[k], normal[k]))[:, None, ...].expand(2, 5, 1, 4).numpy()
        for k in ("old", "reference", "new")
    }
    pair["signed"] = pair["old"] - pair["reference"]
    d = decomposition(pair, np.array([0]), np.array([1]))
    assert d["signed_gap"][0, 0] == 0.25
    np.testing.assert_allclose(d["negative_gap"], d["signed_gap"])
    assert not d["rms_gap"].any() and not d["positive_gap"].any()
    np.testing.assert_allclose(d["old_gap"], d["anchor"] + d["signed_gap"])


def test_hidden_values_cannot_change_that_receivers_reference():
    x = torch.randn((5, 192, 8), generator=torch.Generator().manual_seed(768))
    a, b = {}, {}
    feature(x, a)
    x[:, 176:, 3] += 2.5
    feature(x, b)
    for k in (
        "support",
        "sender",
        "mu",
        "beta",
        "intercept",
        "rho2",
        "sd",
        "reference",
    ):
        left, right = a[k][:, :, 3], b[k][:, :, 3]
        if k == "reference":
            # The reference error, unlike the predictor, includes the observation.
            assert not torch.equal(left, right)
        else:
            assert torch.equal(left, right)
    # If an isolated supported point changes, it cannot create a first-difference pair.
    m = torch.zeros((1, 16), dtype=torch.bool)
    m[0, -1] = True
    v = torch.zeros(1)
    y = torch.full((1, 16), 10.0)
    f = coordinates(y, -y, m, v, v + 1, v + 10, v + 1, v + 1)
    torch.testing.assert_close(f["new"], torch.tensor([[8.0, 0.5, 2.0, 0.0]]))


def test_secant_side_projections_and_partition():
    from hybrid_tsad.lag_masked.reference_excess.secant import terms

    # Channel patterns differ. Projected sides differ from the RMS, but gaps agree.
    s = np.array([[-2.0, -1.0, 1.0, -1.0], [-1.0, 0.0, 0.0, 1.0]])
    v = np.repeat(np.repeat(s[:, None, :, None], 5, 1), 4, 3)
    ref = np.full_like(v, 2.0)
    src = dict(signed=v, new=v.clip(min=0), reference=ref, old=ref + v)
    z, keys = terms(src, np.array([0]), np.array([1]))
    u = dict(zip(keys, z[0]))
    true = np.sqrt(np.mean((2.0 + s) ** 2, axis=1))
    assert not np.allclose(u["old"][:, 0], true)
    np.testing.assert_allclose(u["old"][0] - u["old"][1], true[0] - true[1])
    np.testing.assert_allclose(
        u["discarded"],
        u["both_negative"] + u["one_zero_other_negative"] + u["other_positive"],
    )
    assert np.all(u["other_positive"][0] < 0)
    np.testing.assert_allclose(u["other_positive"][1], 0, atol=1e-15)


def test_zero_explanation_distinguishes_mask_from_clip():
    from hybrid_tsad.lag_masked.reference_excess.zero_origin import classify, partition

    delta = np.array([0.0, 0.0, 0.0, 0.0, -1.0, 1.0])
    flags = classify(
        delta,
        np.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        np.array([0, 0, 1, 1, 1, 1], bool),
        np.array([1, 1, 1, 0, 0, 0], bool),
    )
    assert flags.tolist() == [1, 2, 3, 4, 0, 0]
    signed = np.stack([delta, -np.ones_like(delta)])[:, None, :]
    old = np.ones_like(signed[:, 0])
    z = partition(
        old,
        signed,
        np.stack([flags, np.zeros_like(flags)])[:, None, :],
        np.array([0]),
        np.array([1]),
    )
    assert z.shape == (1, 4, 4)
    np.testing.assert_allclose(z[0, :, :2], 0)
    np.testing.assert_allclose(z[0, :, 2], 1 / 6)
    np.testing.assert_allclose(z[0, :, 3], -1 / 6)
