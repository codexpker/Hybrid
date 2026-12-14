"""Post-hoc audit of normal proxies, with no change to plans or dose."""

from collections import Counter
import numpy as np
import pandas as pd
from .correspondence_data import batches
from .correspondence_predict import ROOT
from .data import digest


def norm(v):
    x = v - v.mean(-1, keepdims=True)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def inspect(kind, d, role):
    p = ROOT / kind / f"{role}{d}.npz"
    with np.load(p) as z:
        info = z["info"]
    assert np.all(info[:, 2] - info[:, 1] >= 192)
    lags = np.array([0, 1, 2, 4, 8, 16, 32])
    rows = []
    step = 16
    for idx, block in enumerate(batches(kind, role, d, step)):
        x, y, g = block
        n, c = x.shape[0], x.shape[3]
        a = np.arange(n)
        ch = info[step * idx : step * (idx + 1), 3].astype(int)
        u = norm(
            x.transpose(0, 1, 3, 2)[:, :, :, np.arange(32, 160) - lags[:, None]].astype(
                float
            )
        )

        def corr(data):
            v = norm(data[a, :, :, ch][:, :, 32:160].astype(float))
            return np.einsum("bqcpt,bqt->bqcp", u, v)

        r = corr(x)
        s = np.minimum(abs(r[:, 0]), abs(r[:, 1])) * (r[:, 0] * r[:, 1] > 0)
        s[a, ch] = 0
        # Tie break follows choose(), which flattens lag before sender.
        best = s.transpose(0, 2, 1).reshape(n, -1).argmax(1)
        lag = best // c
        sender = best % c
        np.testing.assert_allclose(
            s[a, sender, lag], info[step * idx : step * (idx + 1), 5], atol=1e-6
        )
        assert (sender != ch).all()
        swap = y - x
        generic = g - x
        assert np.array_equal(swap != 0, generic != 0)
        np.testing.assert_allclose(
            np.linalg.norm(swap, axis=(2, 3)),
            np.linalg.norm(generic, axis=(2, 3)),
            rtol=1e-5,
            atol=1e-6,
        )
        values = [v[a, :, sender, lag] for v in [r, corr(y), corr(g)]]
        for j in a:
            row = dict(ch=int(ch[j]), lag=int(lags[lag[j]]))
            for name, v in zip(["normal", "relation", "generic"], values):
                row[name] = float(np.mean(np.sign(values[0][j]) * v[j]))
            rows.append(row)
    data = pd.DataFrame(rows)
    common, largest = Counter(data.ch).most_common(1)[0]
    return dict(
        kind=kind,
        source=["TEP", "HAI"][d] if kind == "real" else "synthetic",
        role=role,
        plan=digest(p),
        records=len(np.unique(info[:, 0])),
        pairs=len(data),
        unique=len(np.unique(info[:, :4], axis=0)),
        width=c,
        channels=data.ch.nunique(),
        mode=common,
        mode_share=largest / len(data),
        zero_lag=(data.lag == 0).mean(),
        before=data.normal.mean(),
        swap=data.relation.mean(),
        generic=data.generic.mean(),
        weaker=(data.relation < data.normal).mean(),
    )


if __name__ == "__main__":
    rows = [
        inspect(kind, d, role)
        for kind, d in [("real", 0), ("real", 1), ("syn", 0)]
        for role in ("fit", "select")
    ]
    (ROOT / "tables").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(ROOT / "tables/pair_audit.csv", index=False)
