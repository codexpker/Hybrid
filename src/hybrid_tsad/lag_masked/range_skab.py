"""One-time frozen transfer on the signed SKAB v0.9 protocol. No cross-file windows."""
import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from .range_norm import E, SYNC, SyncRun, archive, digest, read
from .external_common_axis import subset_metrics

PROTOCOL = "3d9f018147211f55b013c55ed4e7c5a5b2965bd280dad92b8c6e0251ecb9b085"
OUT = SYNC / "skab"
METRICS = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC"]


def audit(root):
    files = sorted(root.glob("*/*.csv"))
    assert len(files) == 35
    normal = root/"anomaly-free/anomaly-free.csv"
    def load(f):
        a = pd.read_csv(f, sep=";", parse_dates=["datetime"])
        assert a.datetime.diff().dropna().dt.total_seconds().gt(0).all()
        assert not a.isna().any().any()
        return a
    ref = load(normal)
    channels = list(ref.columns[1:])
    assert len(channels) == 8
    tests = {p: load(p) for p in files if p != normal}
    tests = sorted(tests.items(), key=lambda k: (k[1].datetime.iloc[0], str(k[0])))
    fit = ref[ref.datetime < tests[0][1].datetime.iloc[0]]
    assert len(fit) == 8833
    mu, sd = fit[channels].mean(), fit[channels].std(ddof=0)
    assert sd.min() > 0
    pd.DataFrame(dict(mean=mu, std=sd)).to_csv(OUT/"scaling.csv", index_label="sensor")
    seen = {}
    records, segments, streams = [], [], {}
    for p, a in [(normal, ref)] + tests:
        name = p.relative_to(root).as_posix()
        dt = a.datetime.diff().dt.total_seconds()
        assert list(a.columns[1:9]) == channels
        info = dict(file=name, rows=len(a), first=a.datetime.iloc[0], last=a.datetime.iloc[-1],
                    gaps_gt2=int((dt>2).sum()), two_seconds=int((dt==2).sum()), max_dt=int(dt.max()),
                    sha256_lf=hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest())
        if p == normal:
            records.append(dict(**info, used_scale=len(fit), reason="scaling only, test overlap removed",
                                scored=0, ranked=0, overlap=len(a)-len(fit)))
            continue
        assert set(a.anomaly.unique()) == {0,1}
        b = a[~a.datetime.isin(seen)]
        for t, v in zip(a.datetime, a[channels].to_numpy()):
            assert np.array_equal(seen.setdefault(t, v), v)
        new = b.index.to_series().diff().ne(1) | dt.loc[b.index].gt(2)
        scored = ranked = npos = 0
        for _, g in b.groupby(new.cumsum()):
            n = max(0, len(g)-191)
            key = len(segments)
            y = g.anomaly.to_numpy(dtype=np.int64)[191:]
            ok = n and y.max() > y.min()
            reason = "included" if ok else ("single class" if n else "shorter than 192")
            segments.append(dict(segment=key, file=name, start=g.index[0], stop=g.index[-1]+1,
                                 rows=len(g), scored=n, positives=y.sum(), ranked=n if ok else 0, reason=reason))
            if n:
                streams[key] = (((g[channels]-mu)/sd).to_numpy(dtype="float32"), y)
            scored += n
            if ok:
                ranked += n
                npos += int(y.sum())
        records.append(dict(**info, overlap=len(a)-len(b), used_scale=0, positives=int(a.anomaly.sum()),
                            intervals=int(a.anomaly.diff().fillna(a.anomaly).eq(1).sum()), scored=scored,
                            ranked=ranked, ranked_positives=npos, prefix_loss=len(b)-scored,
                            single_class=scored-ranked, reason="included" if ranked else "no two-class segment"))
    pd.DataFrame(records).to_csv(OUT/"files.csv",index=False)
    pd.DataFrame(segments).to_csv(OUT/"segments.csv",index=False)
    return streams, segments


@torch.inference_mode()
def predict(net, streams):
    net.eval()
    scores = {}
    for i, (x, _) in streams.items():
        windows = torch.tensor(x, device="cuda").unfold(0,192,1).transpose(1,2)
        pred = torch.cat([net.score(chunk.contiguous()) for chunk in windows.split(64)])
        assert pred.shape == (len(x)-191,) and torch.isfinite(pred).all()
        scores[str(i)] = pred.cpu().numpy()
    return scores


def run(root, protocol, audit_only):
    OUT.mkdir(exist_ok=True, parents=True)
    assert hashlib.sha256(protocol.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == PROTOCOL
    streams, segments = audit(root)
    if audit_only:
        return
    receipts = []
    for seed in (2025,2026,2027):
        E.configure(seed)
        for arm in ("A","sync_time","C"):
            run = SyncRun(seed) if arm == "sync_time" else archive(seed)
            path = run.checkpoint(arm,"Z")
            sha = digest(path)
            assert read(path.parent/"done.json")["selected_sha"] == sha
            bank = OUT/f"{arm}_{seed}.npz"
            net, _ = E.load(path)
            start = time.perf_counter()
            scores = predict(net,streams)
            elapsed = time.perf_counter()-start
            with bank.open("xb") as f:
                np.savez(f, **scores)
            receipts.append(dict(seed=seed,arm=arm,checkpoint=sha,bank=digest(bank),
                                 seconds=elapsed,protocol=PROTOCOL,windows=sum(map(len,scores.values()))))
            pd.DataFrame(receipts).to_csv(OUT/"banks.csv",index=False)
            print(arm, seed, elapsed, flush=True)


def evaluate(root):
    streams, segments = audit(root)
    records = pd.read_csv(OUT/"banks.csv")
    assert len(records) == 9 and not records.duplicated(["seed","arm"]).any()
    rows = []
    for row in records.itertuples():
        path = OUT/f"{row.arm}_{row.seed}.npz"
        assert row.protocol == PROTOCOL and digest(path) == row.bank
        with np.load(path) as z:
            for i, (_, y) in streams.items():
                if segments[i]["ranked"]:
                    m = subset_metrics(np.arange(len(y)),z[str(i)],y,0,len(y))
                    rows.append(dict(arm=row.arm,seed=row.seed,file=segments[i]["file"],segment=i,**m))
    df = pd.DataFrame(rows)
    assert np.isfinite(df[METRICS]).all().all()
    df.to_csv(OUT/"segment_scores.csv",index=False)
    files = df.groupby(["arm","seed","file"])[METRICS].mean().reset_index()
    files.to_csv(OUT/"file_scores.csv",index=False)
    seeds = files.groupby(["arm","seed"])[METRICS].mean()
    seeds.to_csv(OUT/"seeds.csv")
    print(seeds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("audit","predict","evaluate"))
    parser.add_argument("data",type=Path)
    parser.add_argument("protocol",type=Path)
    p = parser.parse_args()
    if p.action == "evaluate":
        evaluate(p.data)
    else:
        run(p.data,p.protocol,p.action == "audit")
