"""Causal eight-lead regression using two disjoint sets of target indices."""


def relation(hist):
    """Fit lag-eight slopes on the first 32 pairs, verify on the final 24."""
    x, y = hist[:, :, 0:32], hist[:, :, 8:40]
    xm, ym = x.mean(-1, keepdim=True), y.mean(-1, keepdim=True)
    xc, yc = x - xm, y - ym
    var = xc.square().mean(-1)
    cov = yc @ xc.mT / 32
    slope = cov / (var[:, None, :] + 1e-6)
    mse = yc.square().mean(-1, keepdim=True) - cov * slope
    idx = mse.argmin(-1, keepdim=True)
    sender = hist.gather(1, idx.expand(-1, -1, 64))
    pred = (
        slope.gather(-1, idx) * (sender - sender[:, :, :32].mean(-1, keepdim=True)) + ym
    )
    risk = (pred[:, :, 32:56] - hist[:, :, 40:64]).square().mean(-1, keepdim=True)
    # Matched eight-lead persistence forecasts for the same 24 validation positions.
    base = (
        (hist[:, :, 40:64] - hist[:, :, [39, 47, 55]].repeat_interleave(8, -1))
        .square()
        .mean(-1, keepdim=True)
    )
    gate = (base - risk).clamp_min(0) / (base + 1e-8)
    return pred[:, :, -8:], gate, risk, idx
