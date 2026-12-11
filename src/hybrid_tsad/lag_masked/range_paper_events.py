"""Evaluate sealed scores on fixed public event windows without selecting thresholds."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import Target, digest, tasks
from .range_confirmation import ConfirmationRun
from .range_restoration import RUN, read
from ..native_fraction.measure import labels
from ..timeradar_history_paper import DEV, PAPER, scoring_input
from ..timeradar_history_paper_metrics import past_bank, public_refs, shard_bank


def intervals(y):
    return np.flatnonzero(np.diff(np.r_[False, y.astype(bool), False])).reshape(-1, 2)


def probability(positive, negative):
    ordered = np.sort(negative)
    if not len(positive) or not len(ordered):
        return np.nan
    left = np.searchsorted(ordered, positive, side="left")
    right = np.searchsorted(ordered, positive, side="right")
    return np.mean(left + right) / (2 * len(ordered))


def banks(t, y):
    task = t.task
    lo, hi = t.panels["public"]
    result, sealed = {}, {}
    for method, arm in (("MMA","A"),("Ours","C")):
        scores = []
        for seed in (2025,2026,2027):
            run = RUN if seed == 2025 else ConfirmationRun(seed)
            folder = run.bank(arm,task,"Z")
            receipt = read(folder/"receipt.json")
            assert receipt["input"]["numeric"] == t.identity["numeric"]
            assert receipt["bank"] == digest(folder/"scores.npz")
            a,b = receipt["input"]["panels"]["public"]
            assert a <= lo < hi <= b
            with np.load(folder/"scores.npz") as z:
                scores.append(z["Z_public"][lo-a:hi-a])
            sealed[f"{method}/{seed}"] = receipt["bank"]
        result[method] = scores
    dual = task in ("PSM","SWAT")
    official = past_bank(Path(DEV),task,"native","Z","official") if dual else shard_bank(
        Path(PAPER),task,"official","public")
    _,_,span = scoring_input(Path.cwd(),task,"public")
    references,_ = public_refs(Path.cwd(),Path(PAPER),task,y,np.arange(*span))
    candidates = {"TimeRadar":official, **{name:obj for (name,_),obj in references.items()
                                          if name in ("LEFT","TimeRCD")}}
    for name,(ix,s,sha) in candidates.items():
        where = np.searchsorted(ix,[lo,hi])
        if np.array_equal(ix[slice(*where)],np.arange(lo,hi)):
            result[name] = [s[slice(*where)]]
            sealed[name] = sha
    assert "TimeRadar" in result, task
    return result, sealed


def phase_metrics(score, truth, start, stop, previous, subsequent):
    size = stop - start
    w = min(192,size)
    pre = score[max(previous,start-w):start]
    post = score[stop:min(subsequent,stop+w)]
    adjacent = np.r_[pre,post]
    thirds = np.array_split(score[start:stop],3)
    return dict(adjacent_points=len(adjacent), active_auc=probability(score[start:stop],adjacent),
                onset_auc=probability(thirds[0],adjacent), sustained_auc=probability(thirds[1],adjacent),
                late_auc=probability(thirds[2],adjacent), recovery_auc=probability(post,pre),
                phase_normal_before=len(pre),phase_normal_after=len(post))


def plot_case(t, case, scoremap, output):
    origin = t.panels["public"][0]
    a,b = int(case.start-origin),int(case.stop-origin)
    left,right = max(0,a-192),min(t.panels["public"][1]-origin,b+192)
    idx = np.arange(left,right)
    x = t.x[origin-t.origin+left:origin-t.origin+right]
    active = (idx>=a)&(idx<b)
    # Deterministic signal channel chosen by the biggest absolute mean shift.
    baseline = np.median(x[~active],axis=0) if (~active).any() else np.zeros(x.shape[-1])
    channel = int(np.argmax(abs(x[active].mean(0)-baseline)))
    fig, ax = plt.subplots(2,1,sharex=True,figsize=(7,3.5),layout="constrained")
    fig.suptitle(f"{t.task} · {case.kind} example")
    ax[0].plot(idx+origin,x[:,channel],color="#24344b",lw=.85)
    ax[0].set_ylabel(f"Channel {channel+1}\nstandardized")
    for method in ("Ours","MMA","TimeRadar","LEFT","TimeRCD"):
        if method not in scoremap:
            continue
        s = np.mean([np.searchsorted(np.sort(vec),vec[idx],side="right")/len(vec)
                     for vec in scoremap[method]],axis=0)
        ax[1].plot(idx+origin,s,label=method,lw=.85)
    for axis in ax:
        axis.axvspan(a+origin,b+origin,color="#edb587",alpha=.27)
        axis.grid(alpha=.15)
    ax[1].set(ylabel="Public score\npercentile",xlabel="Sample index")
    ax[1].legend(ncol=3,fontsize=7)
    fig.savefig(output/f"case_{case.domain}_{case.kind}.png",dpi=165)
    plt.close(fig)


def run(output):
    output.mkdir(parents=True,exist_ok=True)
    records, identities = [], []
    for task in tasks():
        t = Target(task)
        lo,hi = t.panels["public"]
        y = labels(task)
        scores, hashes = banks(t,y)
        identities.extend(dict(task=task,identity=k,sha=v,start=lo,stop=hi) for k,v in hashes.items())
        events = intervals(y)
        for j,(a,b) in enumerate(events):
            if a>=hi or b<=lo:
                continue
            length = b-a
            left = max(lo, events[j-1,1] if j else lo)
            right = min(hi,events[j+1,0] if j+1<len(events) else hi)
            start, stop = max(a,lo),min(b,hi)
            for method, vectors in scores.items():
                for k, score in enumerate(vectors):
                    records.append(dict(task=task,domain=task if task in ("PSM","SWAT") else "SMD",
                        channels=t.x.shape[1], method=method, seed=2025+k if len(vectors)==3 else "external",
                        start=start,stop=stop,event_start=a,event_stop=b,complete=(start==a and stop==b),
                        duration=length, duration_bin="<32" if length<32 else "32–191" if length<192 else "192+",
                        **phase_metrics(score,y[lo:hi],start-lo,stop-lo,left-lo,right-lo)))
        print(task,"verified",flush=True)
    raw = pd.DataFrame(records)
    raw.to_csv(output/"events.csv",index=False)
    pd.DataFrame(identities).to_csv(output/"banks.csv",index=False)
    metrics = ["active_auc","onset_auc","sustained_auc","late_auc","recovery_auc"]
    keys = ["domain","task","start","stop","complete","duration","duration_bin","channels"]
    mean = raw.groupby(keys+["method"])[metrics].mean().reset_index()
    mean.groupby(["domain","duration_bin","method"])[metrics].agg(["mean","count"]).to_csv(output/"duration.csv")
    wide = mean.pivot(index=keys,columns="method",values=metrics)
    differences = wide.xs("Ours",axis=1,level=1)-wide.xs("TimeRadar",axis=1,level=1)
    differences.reset_index().to_csv(output/"event_pairs.csv",index=False)
    differences.reset_index().groupby(["domain","task"])[metrics].mean().to_csv(output/"event_device_pairs.csv")
    differences.reset_index().groupby("domain")[["channels","duration",*metrics]].corr(method="spearman").to_csv(
        output/"spearman.csv")
    pool = differences.reset_index().query("complete and duration >= 3").dropna(subset=["active_auc","recovery_auc"])
    cases = []
    for domain,g in pool.groupby("domain"):
        for kind, ascending in (("success",False),("failure",True)):
            case = g.sort_values(["active_auc","task","start"],ascending=[ascending,True,True]).iloc[0].copy()
            case["kind"] = kind
            cases.append(case)
            t = Target(case.task)
            plot_case(t,case,banks(t,labels(t.task))[0],output)
    pd.DataFrame(cases).to_csv(output/"cases.csv",index=False)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    run(cli.parse_args().output)
