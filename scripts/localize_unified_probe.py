"""Describe an existing simulation bank using the generator's known lag-four pairs."""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from hybrid_tsad.unified_lag_probe import generate


def known_pair_error(x):
    n=x.shape[1]//2
    curves=[]
    for end in (416,448,480,512,612):
        a=x[end-16:end,n:2*n]
        b=x[end-20:end-4,:n]
        a=a-a.mean(0)
        b=b-b.mean(0)
        curves.append((a*b).sum(0)/np.sqrt((.001+(a*a).sum(0))*(.001+(b*b).sum(0))))
    return np.abs(curves[-1]-np.mean(curves[:4],axis=0)).mean()


def run(folder):
    with (folder/"points.csv").open() as f:
        points=[r for r in csv.DictReader(f) if r["model"]=="unified"]
    result=[]
    for width in (25,31):
        rows=[r for r in points if int(r["width"])==width]
        seeds=sorted({int(r["seed"]) for r in rows})
        scores={(int(r["seed"]),r["variant"]):r for r in rows}
        data={s:generate(width,s) for s in seeds}
        for coordinate in ("known_generator_pairs","cross4","score"):
            def value(s,v):
                if coordinate=="known_generator_pairs":
                    return known_pair_error(data[s][v])
                return float(scores[s,v][coordinate])
            for control in ("clean","energy_common"):
                positive=np.asarray([value(s,"cross_shift") for s in seeds])
                negative=np.asarray([value(s,control) for s in seeds])
                auc=roc_auc_score(np.repeat([1,0],len(seeds)),np.r_[positive,negative])
                result.append(dict(width=width,coordinate=coordinate,control=control,
                    n=len(seeds),auc=auc,paired_mean=float((positive-negative).mean()),
                    wins=int((positive>negative).sum())))
    with (folder/"localization.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=result[0].keys())
        writer.writeheader()
        writer.writerows(result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("probe_folder",type=Path)
    run(p.parse_args().probe_folder)
