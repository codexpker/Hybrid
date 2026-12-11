"""Record training identity and exact initialization checks for the fixed C supplement."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import engine as E
from .data import digest
from .range_paper_train import ARMS, ROOT, PaperRun, jobs
from .range_restoration import read


@lru_cache(maxsize=6)
def source(seed, arm):
    p=PaperRun(seed).checkpoint(arm,"Z")
    return digest(p),torch.load(p,map_location="cpu",weights_only=False)["model"]


@lru_cache(maxsize=6)
def random_state(seed,arm):
    E.configure(seed)
    return PaperRun(seed).model(arm).state_dict()


def inventory():
    rows=[]
    for task,seed,arm,mode in jobs():
        run=PaperRun(seed)
        dst=run.endpoint(arm,mode,task)
        checkpoint=run.checkpoint(arm,mode,task)
        receipt=run.bank(arm,task,mode)/"receipt.json"
        parent,parent_state=source(seed,arm)
        row=dict(task=task,seed=seed,arm=arm,mode=mode,source=parent,
                 source_path=str(run.checkpoint(arm,"Z")),endpoint=str(dst),
                 checkpoint=str(checkpoint),bank=str(receipt.parent),
                 trained=(dst/"done.json").exists(),scored=receipt.exists())
        if not row["trained"]:
            rows.append(row)
            continue
        meta=read(dst/"done.json")
        initial=torch.load(dst/"initial.pt",map_location="cpu",weights_only=False)
        expected=random_state(seed,arm) if mode.startswith("scratch") else parent_state
        assert initial["step"]==0 and not initial["optimizer"]["state"]
        assert initial["model"].keys()==expected.keys()
        assert all(torch.equal(initial["model"][k],v) for k,v in expected.items()),(task,seed,arm,mode)
        row.update(initial_sha=digest(dst/"initial.pt"),fresh_optimizer=True,exact_initialization=True,
                   seconds=meta["seconds"],steps=meta["steps"],checkpoint_sha=digest(checkpoint),
                   initial_code_sha=initial["code"])
        packet=torch.load(checkpoint,map_location="cpu",weights_only=False)
        row["checkpoint_code_sha"]=packet["code"]
        if mode in ("N","scratch_N"):
            assert meta["steps"]==2000 and not meta["source_replay"]
            assert not meta["target_test_labels_read"]
            assert row["checkpoint_sha"]==meta["selected_sha"]
            plan=dst/"normal_plan.npy"
            assert digest(plan)==meta["plan"]==initial["plan"]
            row.update(target_plan=meta["plan"],source_replay=False,
                       normal_fit=meta["fit_points"],normal_select=meta["select_points"],
                       selected=meta["selected_step"],selection="target normal SELECT, 0/200/.../2000")
            history=torch.load(dst/"latest.pt",map_location="cpu",weights_only=False)["curve"]
            assert [r["step"] for r in history]==list(range(0,2001,200))
            row.update(normal_initial_loss=history[0]["normal_select"],
                       normal_selected_loss=next(r["normal_select"] for r in history if r["step"]==meta["selected_step"]),
                       normal_final_loss=history[-1]["normal_select"])
        else:
            assert meta["steps"]==240 and not meta["target_labels_read"]
            assert meta["reference_z"]==parent and row["checkpoint_sha"]==meta["checkpoint"]
            row.update(source_replay=True,source_plan=meta["plan"],
                       support=meta["support_qualification"]["new_plan_sha"],selected=240,
                       rank_scale=meta["rank_scale"],selection="fixed terminal, 240 updates")
        if row["scored"]:
            scored=read(receipt)
            assert scored["parent"]==row["checkpoint_sha"]
            assert scored["bank"]==digest(receipt.with_name("scores.npz"))
            row.update(score_sha=scored["bank"],score_seconds=scored["seconds"])
        rows.append(row)
    frame=pd.DataFrame(rows)
    assert len(frame)==516
    normal=frame[frame["mode"].isin(["N","scratch_N"]) & frame.trained]
    for _,group in normal.groupby(["task","seed"]):
        assert group.target_plan.nunique()==1
    few=frame[~frame["mode"].isin(["N","scratch_N"]) & frame.trained]
    for _,group in few.groupby(["task","seed"]):
        assert group.support.nunique()==1 and group.source_plan.nunique()==1
    frame.to_csv(ROOT/"asset_inventory.csv",index=False)
    print(f"Verified {frame.trained.sum()}/516 completed initializations and checkpoints",flush=True)


if __name__=="__main__":
    inventory()
