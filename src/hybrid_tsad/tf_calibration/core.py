import numpy as np
import json
import hashlib
from pathlib import Path

CFG = json.loads(Path(__file__).with_name("plan.json").read_text())
ROOT = Path("results/tf_calibration_1219_v8")
OUT = ROOT / "release"
YEARS = CFG["years"]
MEAN = "2026-27"
ARMS = CFG["arms"]
U = "U-local"
DOM = list(CFG["query"])


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def path(y):
    return ROOT / str(y)


def read(p):
    return json.loads(p.read_text())


def save(name, x):
    import pandas as pd

    OUT.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(x).to_csv(OUT / (name + ".csv"), index=False, float_format="%.17g")


def table(name):
    import pandas as pd

    return pd.read_csv(
        OUT / (name + ".csv"), dtype={"seed": str}, float_precision="round_trip"
    )


def avg(v, keys):
    import pandas as pd

    df = pd.DataFrame(v)
    df["seed"] = df.seed.astype(str)
    h = df[df.seed.isin(["2026", "2027"])].groupby(keys, dropna=False)
    assert h.size().eq(2).all()
    return pd.concat(
        [df, h.mean(numeric_only=True).reset_index().assign(seed=MEAN)],
        ignore_index=True,
    )


def parts(x):
    x = np.asarray(x, dtype=np.float64)
    if x.shape[-1] < 3 or not np.isfinite(x[..., :3]).all():
        raise ValueError("invalid components")
    r = x[..., 1] + x[..., 2]
    return np.stack([r, x[..., 0] - r], -1)


def quant(x):
    a, b, c = np.quantile(x, [0.25, 0.5, 0.75], axis=0, method="linear")
    return b, c - a


def fit(x, src):
    med, raw = quant(parts(x))
    floor = np.maximum(1e-6, 0.1 * quant(parts(src))[1])
    return dict(
        center=med.tolist(),
        width=np.maximum(raw, floor).tolist(),
        iqr=raw.tolist(),
        floor=floor.tolist(),
        clamped=(raw < floor).tolist(),
    )


def apply(x, s):
    if s is None:
        return x[..., 0]
    return np.arcsinh((parts(x) - s["center"]) / s["width"]).mean(axis=-1)


def tests():
    a = np.ones((8, 3))
    b = a.copy()
    b[3, 1] += 1e-10
    for v in [a, b]:
        u = fit(v, a)
        assert all(u["clamped"]) and np.isfinite(apply(v, u)).all()
        assert np.array_equal(apply(v, None), v[:, 0])
    x = np.array([[1, 0, 0], [2, 1, 0], [3, 1, 1]], float)
    y = x[[0, 0, 0, 1, 2]]
    assert fit(y, x)["center"] != fit(x, x)["center"]
    s = apply(y, fit(y, x))
    assert s[0] == s[1] == s[2]
    try:
        parts(np.array([[1.0, np.nan, 0]]))
    except ValueError:
        return
    raise AssertionError("nonfinite")
