"""One conditional normality operation on aligned inverse-reconstruction and lag innovations."""

from dataclasses import dataclass

import numpy as np

LAGS = (1, 4, 8)
SPAN = 32
FLOOR = 0.05
RIDGE = 0.05


def candidates(history):
    """Past strength/stability top decile, in raw measured time coordinates."""
    C = history.shape[1]
    ix = len(history) - np.arange(3, -1, -1)[:, None] * 32 + np.arange(-16, 0)

    def unit(t):
        v = history[t] - history[t].mean(1, keepdims=True)
        return v / np.sqrt((v * v).sum(1, keepdims=True) + 0.001)

    edges = np.where(~np.eye(C, dtype=bool))
    keep = np.zeros((C, len(LAGS), C), bool)
    for j, lag in enumerate(LAGS):
        k = unit(ix).transpose(0, 2, 1) @ unit(ix - lag)
        q = (abs(k.mean(0)) - k.std(0))[edges]
        selected = np.argsort(-q, kind="stable")[: int(np.ceil(0.1 * len(q)))]
        keep[edges[0][selected], j, edges[1][selected]] = True
    return keep.reshape(C, -1)


def block(t):
    y = t[8:]
    own = t[7:-1]
    drivers = np.concatenate([t[8 - len_lag : len(t) - len_lag] for len_lag in LAGS], 1)
    return y, own, drivers


@dataclass
class PastReference:
    receiver_mean: np.ndarray
    own_mean: np.ndarray
    coefficient: np.ndarray
    driver: np.ndarray
    lag: np.ndarray
    driver_mean: np.ndarray
    partial_slope: np.ndarray
    beta: np.ndarray
    accepted: np.ndarray
    scale: np.ndarray

    def residual(self, current):
        idx = np.arange(8, len(current))
        own = current[idx - 1] - self.own_mean
        base = current[idx] - (self.receiver_mean + self.coefficient * own)
        v = (
            current[idx[:, None] - self.lag, self.driver]
            - self.driver_mean
            - self.partial_slope * own
        )
        return base, base - self.beta * self.accepted * v


def reference(history):
    if (
        history.ndim != 2
        or history.shape[0] not in (256, 512)
        or history.shape[1] < 2
        or not np.isfinite(history).all()
    ):
        raise ValueError("Expected a finite 256- or 512-sample multivariate history")
    H, C = history.shape
    a, b, c = history[: H // 2], history[H // 2 : 3 * H // 4], history[3 * H // 4 :]
    y, own, drivers = block(a)
    ym, om, dm = y.mean(0), own.mean(0), drivers.mean(0)
    y = y - ym
    own = own - om
    drivers = drivers - dm
    oo = (own * own).sum(0)
    coeff = (own * y).sum(0) / (oo + 1e-6)
    residual = y - own * coeff
    projection = (own.T @ drivers) / (oo[:, None] + 1e-6)
    xy = residual.T @ drivers - (residual * own).sum(0)[:, None] * projection
    xx = np.maximum(
        (drivers * drivers).sum(0)[None, :]
        - 2 * projection * (own.T @ drivers)
        + projection**2 * oo[:, None],
        0,
    )
    gain = xy**2 / (xx + 1e-6)
    mask = candidates(a)
    chosen = np.where(mask, gain, -np.inf).argmax(1)
    ix = np.arange(C)
    valid = mask.any(1) & (xx[ix, chosen] > 1e-6)
    edge_beta = xy[ix, chosen] / (xx[ix, chosen] + 1e-6)
    ref = PastReference(
        ym,
        om,
        coeff,
        chosen % C,
        np.asarray(LAGS)[chosen // C],
        dm[chosen],
        projection[ix, chosen],
        edge_beta,
        valid.copy(),
        np.ones(C),
    )
    gains = []
    checks = []
    for segment in (b, c):
        u, r = ref.residual(segment)
        effect = u - r
        checks.append((u * u).mean(0) > (r * r).mean(0))
        checks.append(((u - u.mean(0)) * (effect - effect.mean(0))).mean(0) > 0)
        gains.append(np.mean(u * u - r * r, 0))
    ref.accepted = valid & np.logical_and.reduce(checks)
    val = np.concatenate([ref.residual(segment)[1] for segment in (b, c)])
    ref.scale = np.sqrt(np.mean(val * val, axis=0) + FLOOR**2)
    return ref


def coordinates(current, copies, ref):
    # Copies arrive after the native decoder, inverse FRFT and absolute-value operation.
    if current.shape != (100, len(ref.scale)) or copies.shape != (10, *current.shape):
        raise ValueError("Expected ten individual time-domain copies aligned to W100")
    if not np.isrealobj(copies) or not np.isfinite(copies).all() or not np.isfinite(current).all():
        raise ValueError("Nonfinite or non-time-domain reconstruction")
    pred = copies.mean(0)
    var = copies.var(0, ddof=1)
    assert pred.shape == current.shape
    own, res = ref.residual(current)
    tf = np.arcsinh((current[-SPAN:] - pred[-SPAN:]) / np.sqrt(var[-SPAN:] + FLOOR**2))
    uncert = np.log1p(var[-SPAN:])
    rel = np.arcsinh(res[-SPAN:] / ref.scale)
    return np.stack((tf, uncert, rel), axis=-1), own[-SPAN:], res[-SPAN:]


def fit(windows):
    # Equal domain, record and then window weights. Channels and times share coefficients.
    def weighted(f):
        domain = []
        for group in sorted({k[0] for k in windows}):
            record = []
            for rid in sorted({k[1] for k in windows if k[0] == group}):
                record.append(
                    np.mean([f(x) for k, x in windows.items() if k[:2] == (group, rid)], axis=0)
                )
            domain.append(np.mean(record, axis=0))
        return np.mean(domain, axis=0)

    mu = weighted(lambda x: x.mean(axis=(0, 1)))
    sd = np.sqrt(np.maximum(weighted(lambda x: ((x - mu) ** 2).mean(axis=(0, 1))), 1e-8))

    def second(x):
        z = ((x - mu) / sd).reshape(-1, 3)
        return z.T @ z / len(z)

    cov = weighted(second)
    precision = np.linalg.inv(cov[:2, :2] + RIDGE * np.eye(2))
    beta = precision @ cov[:2, 2]
    variance = max(1e-6, cov[2, 2] - 2 * beta @ cov[:2, 2] + beta @ cov[:2, :2] @ beta)
    return dict(
        mu=mu.tolist(),
        sd=sd.tolist(),
        beta=beta.tolist(),
        variance=float(variance),
        tf_precision=precision.tolist(),
    )


def fields(features, model):
    z = (features - np.array(model["mu"])) / np.array(model["sd"])
    t = z[:, :, :2]
    r = z[:, :, 2]
    return dict(
        tf=np.einsum("tci,ij,tcj->tc", t, model["tf_precision"], t) / 2,
        relation=r * r,
        joint=(r - t @ model["beta"]) ** 2 / model["variance"],
    )


def endpoint(field):
    return float(field.mean(0).max())
