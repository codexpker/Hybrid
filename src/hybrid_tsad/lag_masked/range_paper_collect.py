"""Compute endpoint metrics only after the corresponding score bank is sealed."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .data import digest
from .external_common_axis import subset_metrics
from .range_confirmation import ConfirmationRun
from .range_paper_train import ROOT, SEEDS
from .range_restoration import RUN, read
from .range_restoration_results import score_metrics
from ..native_fraction.measure import labels

AXES = Path("results/lag_masked_range_confirmation_v1")


def external(folder, axes):
    rec = read(folder / "receipt.json")
    assert digest(folder / "scores.npz") == rec["bank"] and not rec["labels_read"]
    task = rec["task"]
    y = labels(task)
    left, right, _ = axes[task, "public"]
    with np.load(folder / "scores.npz") as data:
        ix, score, available = data["index"], data["score"], data["available"]
    assert np.all(np.diff(ix) == 1) and (available >= ix).all()
    start, stop = max(left, int(ix[0])), min(right, int(ix[-1])+1)
    meta = dict(task=task, panel="public", start=start, stop=stop,
                axis="original" if (start,stop)==(left,right) else rec["method"]+"_common")
    rows = [dict(**meta, arm=rec["method"], seed=2025, mode="target_normal",
                 bank=rec["bank"], checkpoint=rec["checkpoint"], delay_max=int((available-ix).max()),
                 **subset_metrics(ix, score, y, start, stop))]
    if meta["axis"] != "original":
        for seed in SEEDS:
            run = RUN if seed == 2025 else ConfirmationRun(seed)
            for arm in ("A","C"):
                bank = run.bank(arm,task,"Z")
                witness = read(bank/"receipt.json")
                assert digest(bank/"scores.npz") == witness["bank"]
                a,b = witness["input"]["panels"]["public"]
                with np.load(bank/"scores.npz") as measured:
                    val = subset_metrics(np.arange(a,b),measured["Z_public"],y,start,stop)
                rows.append(dict(**meta, arm=arm,seed=seed,mode="Z",bank=witness["bank"],
                                 checkpoint=witness["parent"],delay_max=0,**val))
    return rows


def one(args):
    folder, axes, common, dst, is_external = args
    cache = dst / ("__".join(folder.relative_to(ROOT).parts)+".csv")
    if cache.exists():
        return
    if is_external:
        rows = external(folder,axes)
    else:
        receipt = read(folder/"receipt.json")
        assert receipt["parent"] == digest(Path(receipt["checkpoint"]))
        rows = score_metrics((folder,axes,common))
    temp = cache.with_suffix(".partial")
    pd.DataFrame(rows).to_csv(temp,index=False)
    temp.replace(cache)


def collect(watch):
    axes = {(r.task,r.panel):(r.start,r.stop,r.positives)
            for r in pd.read_csv(AXES/"axis_registry.csv").itertuples()}
    common = {(r.task,r.panel):(r.common_start,r.common_stop)
              for r in pd.read_csv(AXES/"planned_catch_axes.csv").itertuples()}
    cache = ROOT/"metrics"
    cache.mkdir(exist_ok=True)
    while True:
        receipts = sorted((ROOT/"banks").glob("*/*/*/*/receipt.json"))
        public = sorted((ROOT/"external").glob("*/*/receipt.json"))
        jobs = [(p.parent,axes,common,cache,flag) for paths,flag in ((public,True),(receipts,False))
                for p in paths if not (cache/("__".join(p.parent.relative_to(ROOT).parts)+".csv")).exists()]
        with ProcessPoolExecutor(max_workers=4) as pool:
            for _ in pool.map(one,jobs):
                pass
        files = sorted(cache.glob("*.csv"))
        if files:
            tmp = ROOT/"entity.partial"
            pd.concat([pd.read_csv(f,float_precision="round_trip") for f in files],
                      ignore_index=True).to_csv(tmp,index=False)
            tmp.replace(ROOT/"entity.csv")
        print(f"Evaluated {len(files)} banks; project {len(receipts)}/516, external {len(public)}/90",flush=True)
        if not watch or (len(receipts)==516 and len(public)==90):
            return
        time.sleep(60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    collect(parser.parse_args().watch)
