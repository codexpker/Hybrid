"""Real-data CATCH author adapter and deterministic PCA residual baseline.

Author code stays in the private checkout. No model/data is redistributed.
Training/scoring do not import target labels; metric collection is separate.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
import types

import numpy as np
import pandas as pd

from .data import Target, digest, tasks, write

OUT = Path("results/lag_masked_external_v1")
AUTHOR = Path("repos/CATCH")
REV = "3647c69be5eb56649b072596cf89098e689e20c3"
SEED = 2025


def array_sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def raw_data(task):
    """Use existing byte-checked real observations, not a C=2 fixture."""
    from ..trajectory_experiment import target, ROLES
    if task in ("PSM", "SWAT"):
        normal = np.concatenate([target(Path.cwd(), task, p) for p in ("FIT", "SELECT")])
        test = np.asarray(target(Path.cwd(), task, "TEST"))
        cut = ROLES[task]["FIT"][1]
    else:
        from ..left_smd28_author import bindings, checked_data
        from ..left_smd_targets import roles
        rec = bindings(Path.cwd())[task]
        normal = checked_data(Path.cwd(), rec, "train")
        test = checked_data(Path.cwd(), rec, "test")
        cut = roles(rec)["scaler_fit"][1]
    t = Target(task)
    assert normal.ndim == test.ndim == 2 and normal.shape[1] == test.shape[1]
    assert test.shape == t.x.shape and normal.shape[1] == t.identity["channels"]
    return np.asarray(normal, dtype="float64"), np.asarray(test, dtype="float64"), cut, t


def author_module():
    # Same two compatibility shims as the sealed PSM CATCH runs; no model patch.
    if not hasattr(np, "Inf"):
        np.Inf = np.inf
    sys.path.insert(0, str(AUTHOR.resolve()))
    name = "ts_benchmark.baselines.time_series_library"
    proxy = types.ModuleType(name)
    proxy.__path__ = [str((AUTHOR / "ts_benchmark/baselines/time_series_library").resolve())]
    sys.modules[name] = proxy
    from ts_benchmark.baselines.catch.CATCH import CATCH
    return CATCH


def author_config(task):
    kind = "SWAT" if task == "SWAT" else ("PSM" if task == "PSM" else "SMD")
    shell = AUTHOR / f"scripts/multivariate_detection/detect_score/{kind}_script/CATCH.sh"
    params = json.loads(re.search(r"--model-hyper-params '(.*?)'", shell.read_text()).group(1))
    expected = json.loads(Path("scripts/CATCH_expected_tree_20261029.json").read_text())
    files = {}
    for row in expected:
        p = row["path"]
        if p.startswith("ts_benchmark/baselines/catch/") or p in (
            "ts_benchmark/baselines/utils.py", str(shell.relative_to(AUTHOR))):
            b = (AUTHOR / p).read_bytes()
            assert hashlib.sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest() == row["sha"], p
            files[p] = digest(AUTHOR / p)
    return params, files, shell


def register():
    """Write all choices before any new fitting, without looking at labels."""
    config = dict(parent="b17f78dddc867d9e8e1a89283cf2417b97d6e6eb", seed=SEED,
        tasks=[t for t in tasks() if t != "PSM"],
        PCA=dict(implementation="sklearn.decomposition.PCA, full SVD", variance=.95,
            max_components="C-1", fit_cap=50000, sampling="equally spaced FIT indices",
            scaler="StandardScaler on the same lawful normal FIT only",
            loss="mean squared orthogonal reconstruction residual", selection="none; normal variance rule"),
        CATCH=dict(revision=REV, seed=SEED, entry="ts_benchmark.baselines.catch.CATCH.detect_fit/detect_score",
            normal_split="native chronological 80/20 of the complete normal training record",
            scaler="native StandardScaler fitted only on the native 80% FIT",
            selection="native validation reconstruction MSE early stopping",
            evaluation_rng=2024, params={t:author_config(t)[0] for t in ("SWAT", "machine-1-1")},
            shims=["np.Inf=np.inf", "bypass unrelated time_series_library package imports"],
            score="native flattened nonoverlapping thre windows; score released at containing window end"),
        no_query_training_or_selection=True, no_new_hyperparameter_search=True)
    path = OUT / "registration.json"
    if path.exists():
        assert json.loads(path.read_text()) == config
    else:
        write(path, config)
    return config


def pca(task):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    register()
    dst = OUT / "PCA" / task
    if (dst / "receipt.json").exists():
        return
    started = time.perf_counter()
    normal, test, cut, t = raw_data(task)
    scaler = StandardScaler().fit(normal[:cut])
    idx = np.linspace(0, cut-1, min(50000, cut), dtype="int64")
    fit = scaler.transform(normal[idx])
    p = PCA(svd_solver="full").fit(fit)
    k = min(normal.shape[1]-1, int(np.searchsorted(np.cumsum(p.explained_variance_ratio_), .95)+1))
    dst.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst / "model.npz", mean=p.mean_, components=p.components_[:k],
        scaler_mean=scaler.mean_, scaler_scale=scaler.scale_, fit_indices=idx)
    score = []
    for i in range(0, len(test), 65536):
        x = scaler.transform(test[i:i+65536]) - p.mean_
        r = x - (x @ p.components_[:k].T) @ p.components_[:k]
        score.append(np.square(r).mean(1))
    score = np.concatenate(score)
    assert np.isfinite(score).all() and len(score) == len(test)
    np.savez_compressed(dst / "scores.npz", score=score,
        index=np.arange(len(test), dtype="int64") + t.origin)
    write(dst / "receipt.json", dict(task=task, method="PCA", seed=None, status="complete",
        bank=digest(dst / "scores.npz"), model=digest(dst / "model.npz"),
        origin=t.origin, stop=t.origin+len(test), channels=normal.shape[1],
        normal_sha256=array_sha(normal), test_sha256=array_sha(test), FIT=[0, cut],
        pca_fit_points=len(idx), components=k, code=digest(__file__),
        input=t.identity, training_labels=False, selection="95% normal FIT explained variance; cap C-1",
        permission="Target normal FIT-only scaler and PCA", context="one observation",
        timing="Per timestamp", seconds=time.perf_counter()-started))
    print(json.dumps(dict(task=task, method="PCA", complete=True)), flush=True)


def catch(task, profile=False):
    import torch
    register()
    dst = OUT / "CATCH" / task / ("profile" if profile else str(SEED))
    if (dst / "receipt.json").exists():
        return
    if (dst / "config.json").exists():
        raise FileExistsError(f"Unfinished attempt retained at {dst}; inspect rather than overwrite")
    dst.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    normal, test, _, t = raw_data(task)
    params, sources, shell = author_config(task)
    CATCH = author_module()
    model = CATCH(**params)
    config = dict(task=task, seed=SEED, params=params, defaults=vars(model.config),
        author_revision=REV, author_sources=sources, author_shell=str(shell),
        normal_shape=list(normal.shape), test_shape=list(test.shape), normal_sha256=array_sha(normal),
        test_sha256=array_sha(test), input=t.identity, code=digest(__file__),
        torch=torch.__version__, device=os.environ.get("CUDA_VISIBLE_DEVICES"),
        profile_only=profile, labels_read=False)
    write(dst / "config.json", config)
    main_times=[]; trace=[]
    original = torch.optim.Adam.step
    class ProfileComplete(Exception):
        pass
    def observed(opt, *a, **kw):
        grads=[p.grad for g in opt.param_groups for p in g["params"] if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        result=original(opt,*a,**kw)
        kind="main" if opt is getattr(model,"optimizer",None) else "mask"
        trace.append(kind)
        if kind == "main":
            torch.cuda.synchronize();main_times.append(time.perf_counter())
            if profile and len(main_times) == 12:
                raise ProfileComplete()
        return result
    torch.optim.Adam.step=observed
    start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    frame=lambda x:pd.DataFrame(x,index=pd.date_range("2000-01-01",periods=len(x),freq="s"))
    try:
        try:
            model.detect_fit(frame(normal),None)
        except ProfileComplete:
            assert profile
    finally:
        torch.optim.Adam.step=original
    fit_seconds=time.perf_counter()-start
    if profile:
        write(dst / "receipt.json",dict(status="profile_only",task=task,seed=SEED,
            median_step_seconds=float(np.median(np.diff(main_times))),
            batches_per_epoch=len(model.train_data_loader),epochs=model.config.num_epochs,
            parameters=sum(p.numel() for p in model.model.parameters()),seconds=fit_seconds,
            peak_allocated_bytes=torch.cuda.max_memory_allocated()))
        return
    state={k:v.detach().cpu() for k,v in model.early_stopping.check_point.items()}
    assert state and all(torch.isfinite(v).all() for v in state.values())
    torch.save(state,dst / "selected.pt")
    np.savez_compressed(dst / "scaler.npz",mean=model.scaler.mean_,scale=model.scaler.scale_,var=model.scaler.var_)
    # Native scoring is stochastic; fixed evaluation stream, unrelated to labels.
    random.seed(2024);np.random.seed(2024);torch.manual_seed(2024);torch.cuda.manual_seed_all(2024)
    score=np.asarray(model.detect_score(frame(test))[0]).reshape(-1)
    width=model.config.seq_len
    assert len(score)==len(test)//width*width and np.isfinite(score).all()
    np.savez_compressed(dst / "scores.npz",score=score,
        index=np.arange(len(score),dtype="int64")+t.origin)
    assert sources=={p:digest(AUTHOR / p) for p in sources}
    write(dst / "receipt.json",dict(status="complete",task=task,method="CATCH",seed=SEED,
        bank=digest(dst / "scores.npz"),model=digest(dst / "selected.pt"),
        config=digest(dst / "config.json"),origin=t.origin,stop=t.origin+len(score),
        input=t.identity,FIT=[0,int(len(normal)*.8)],SELECT=[int(len(normal)*.8),len(normal)],
        training_labels=False, test_features_passed_to_fit=False, author_revision=REV,
        selection="native validation reconstruction loss early stopping",width=width,
        permission="Target normal native 80/20 FIT/SELECT; FIT-only scaler",
        context=f"Nonoverlapping W{width} retrospective native scores",
        timing="Containing native window end; earlier scores unavailable online at their own timestamp",
        optimizer_steps={k:trace.count(k) for k in ("main","mask")},
        fit_seconds=fit_seconds,seconds=time.perf_counter()-start,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),source_unchanged=True))


def measure():
    """Labels first enter after corresponding banks and receipts are sealed."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    from ..native_fraction.measure import labels, volumes
    from ..left_smd_reliability_eval import independent_check
    rows=[]
    for path in sorted(OUT.glob("*/*/**/receipt.json")):
        rec=json.loads(path.read_text())
        if rec["status"] != "complete":
            continue
        bank=path.parent / "scores.npz"
        assert digest(bank)==rec["bank"]
        with np.load(bank) as z:
            indices=z["index"];score=z["score"]
        t=Target(rec["task"]);lab=labels(rec["task"])
        for panel,(start,stop) in t.panels.items():
            a=max(start,int(indices[0]));b=min(stop,int(indices[-1])+1)
            at=(indices>=a)&(indices<b)
            assert np.array_equal(indices[at],np.arange(a,b))
            y=lab[a:b];s=score[at]
            ap=average_precision_score(y,s);roc=roc_auc_score(y,s)
            assert np.max(np.abs(np.asarray(independent_check(y,s))-[ap,roc]))<1e-10
            vp,vr=volumes(y,s)
            rows.append(dict(task=rec["task"],method=rec["method"],seed=rec["seed"],panel=panel,
                start=a,stop=b,positives=int(y.sum()),AP=ap,ROC_AUC=roc,VUS_PR=vp,VUS_ROC=vr,
                bank_sha256=rec["bank"],permission=rec["permission"],context=rec["context"],
                timing=rec["timing"],source=rec.get("author_revision","sklearn PCA full SVD"),
                path=str(bank),status="complete" if (a,b)==(start,stop) else "partial_axis_native_tail"))
    pub=OUT / "published";pub.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(pub / "entity.csv",index=False)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["register","pca","catch","profile","measure"])
    p.add_argument("--task",default="SWAT")
    args=p.parse_args()
    if args.mode=="register":register()
    elif args.mode=="pca":
        for task in ([args.task] if args.task!="all" else [t for t in tasks() if t!="PSM"]):pca(task)
    elif args.mode in ("catch","profile"):catch(args.task,args.mode=="profile")
    else:measure()
