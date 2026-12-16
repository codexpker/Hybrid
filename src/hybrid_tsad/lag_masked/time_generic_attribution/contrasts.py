"""Linear paired contrasts of observed scores, including both orientations of the 2 x 2."""

import numpy as np

ORDER = (("Time", "Base"), ("Time", "Generic"), ("FrFT", "Base"), ("FrFT", "Generic"))
CONTRASTS = {
    "Generic-Time": (-1, 1, 0, 0),
    "Generic-FrFT": (0, 0, -1, 1),
    "FrFT-Base": (-1, 0, 1, 0),
    "FrFT-Generic": (0, -1, 0, 1),
    "interaction": (1, -1, -1, 1),
}


def effects(values):
    a = np.stack([values[k] for k in ORDER])
    result = {s: np.tensordot(c, a, axes=(0, 0)) for s, c in CONTRASTS.items()}
    np.testing.assert_allclose(
        result["interaction"],
        result["Generic-FrFT"] - result["Generic-Time"],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        result["interaction"], result["FrFT-Generic"] - result["FrFT-Base"], atol=1e-12
    )
    return result


def spread(x):
    v = np.asarray(x, dtype=float)
    assert np.isfinite(v).all() and v.ndim == 1 and len(v) > 0
    pos = np.sort(v[v > 0])
    return dict(
        mean=v.mean(),
        median=np.median(v),
        n=len(v),
        wins=len(pos),
        ties=(v == 0).sum(),
        losses=(v < 0).sum(),
        top3=pos[-3:].sum() / pos.sum() if pos.size else np.nan,
    )


def split(arms):
    """Same background within each contrast, balanced directions for pooled AP."""
    if len(arms) == 4:
        ee, ll, el, le = arms
        return {
            "both": (arms, 2),
            "EL-EE": (np.stack([ee, el]), 1),
            "LE-LL": (np.stack([ll, le]), 1),
        }
    assert len(arms) == 3
    return {
        "both": (arms, 1),
        "positive": (arms[[0, 1]], 1),
        "negative": (arms[[0, 2]], 1),
    }


def aggregate_curves(samples):
    """Keep the set of devices fixed and combine all seeds using common draws."""
    mean = np.mean([np.mean(v, axis=0) for v in samples.values()], axis=0)
    levels = {("level/" + r + "-" + o): mean[:, :, j] for j, (r, o) in enumerate(ORDER)}
    differences = effects({k: mean[:, :, i] for i, k in enumerate(ORDER)})
    assert not set(levels).intersection(differences)
    return levels | differences
