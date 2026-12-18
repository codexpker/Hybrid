"""Pre-public invariants and source SELECT diagnostics, with no target labels."""

import time
import torch
import pandas as pd
from ..lag_masked.data import Source, digest, write
from .checks import isolation
from .model import Model, STATES, ROOT, CFG, SCALES, EXTRA, read, code, raw_inputs
from .scores import Scores, parameters, ready, TF


@torch.no_grad()
def check(m, engine, b):
    tf = m.tf(b, b.isfinite())
    z, rows, _, s = m(b, detail=True)
    assert torch.equal(tf["local"], z[0, ..., 0])
    assert torch.equal(tf["system"], engine(z)[TF])
    for j, n in enumerate(SCALES):
        if n != 16:
            for k in range(1, 4):
                assert torch.equal(z[0, :, :, j], z[k, :, :, j])
        for k in ("AR16", "A-MS", "AR-MS") if n == 16 else ("AR-MS",):
            assert torch.equal(rows["A-MS"][j][1], rows[k][j][1])
        if n == 16:
            assert torch.equal(rows["A16"][j][1], rows["A-MS"][j][1])
    isolation(m, b)
    return float(s.min())


def select_data(src):
    for j, d in enumerate(["TEP", "HAI"]):
        ids, ends = zip(*src.panel("select", j))
        x = torch.from_numpy(src.windows(j, ids, ends, "select")).cuda().mT.contiguous()
        yield d, x


@torch.no_grad()
def evaluate():
    ready()
    start = time.monotonic()
    src = Source()
    assert read(ROOT / "plan.json")["code"] == code()
    net = Model(STATES)
    initial = Model(["A-MS"], training="A-MS")
    coeff = parameters()
    engine = Scores(net.tf.bias, coeff)
    init = []
    audit = {}
    for k in ("A-MS", "R16", "AR16", "AR-MS"):
        doc = read(ROOT / k / "final.json")
        assert doc["config"] == digest(ROOT / "plan.json")
        if k != "A-MS":
            init.append(doc["init"])
        assert doc["complete"] == 32000
        audit[k] = doc["sha"]
    assert len(set(init)) == 1
    errors = []
    calibration = []
    for domain, x in select_data(src):
        check(net, engine, x[:2])
        buckets = {}
        scores = []
        for b in x.split(12):
            z, rows, _, s = net(b, detail=True)
            scores.append(engine(z))
            for j, n in enumerate(SCALES):
                target = b[..., -n:]
                for k in STATES:
                    _, own, mu, freq = rows[k][j]
                    y, v, _, _, _ = raw_inputs(b, b.isfinite())
                    y = y[..., -n:]
                    spec = (net.tf.transform(y) - freq) * s[..., None]
                    metrics = torch.stack(
                        [
                            ((y - own) * s).square().sum(),
                            ((y - mu) * s).square().sum(),
                            spec.abs().sum(),
                            ((y - own) * s).abs().sum(),
                            ((y - mu) * s).abs().sum(),
                        ]
                    )
                    buckets[k, n] = buckets.get((k, n), 0) + metrics
                if n in EXTRA:
                    pred = initial.own(b, b.isfinite(), n)
                    buckets["init", n] = (
                        buckets.get(("init", n), 0) + (pred - target).square().sum()
                    )
        for (k, n), a in buckets.items():
            count = len(x) * x.size(1) * n
            d = dict(domain=domain, state=k, scale=n, windows=len(x))
            if k == "init":
                d["own_mse"] = a.item() / count
            else:
                for key, val in zip(
                    ["own_mse", "joint_mse", "spec_mae", "own_mae", "joint_mae"],
                    a.tolist(),
                ):
                    d[key] = val / (
                        len(x) * x.size(1) * (n + 2) if key == "spec_mae" else count
                    )
            errors.append(d)
        for name in scores[0]:
            y = torch.cat([b[name] for b in scores]).cpu().numpy()
            calibration.extend(
                dict(domain=domain, model=name, score=float(v)) for v in y
            )
    pd.DataFrame(errors).to_csv(ROOT / "select.csv", index=False)
    c = pd.DataFrame(calibration)
    thresholds = c.groupby("model").score.quantile(0.95).to_dict()
    c["over"] = c.score > c.model.map(thresholds)
    c.groupby(["model", "domain"], as_index=False).over.mean().to_csv(
        ROOT / "source_fpr.csv", index=False
    )
    write(
        ROOT / "frozen.json",
        dict(
            config=CFG,
            sha=audit,
            coeff=coeff,
            bias=net.tf.bias.item(),
            thresholds=thresholds,
            seconds=time.monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
        ),
    )
    print("passed", audit)


if __name__ == "__main__":
    torch.set_num_threads(1)
    evaluate()
