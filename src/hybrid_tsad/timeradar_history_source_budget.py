"""One fixed source-budget extension for the matched TimeRadar history study."""
import argparse
from pathlib import Path
import shutil

import numpy as np
import torch

from .left_smd_source import source_pools
from .native_v_conditioning import sha
from .timeradar_history_experiment import ABLATIONS, SEED, fit, pools, source_draws
from .timeradar_history_paper import DEV, PAPER, SMD, read, score_target
from .timeradar_history_paper_ext import controlled
from .timeradar_history_smd import array_hash
from .trajectory_experiment import dump


BUDGET = 1920
PREFIX = 240
ARMS = {"tep_smd": ("native", "history", *ABLATIONS), "tep_hai": ("native", "history")}
BASE = {"tep_smd": DEV, "tep_hai": SMD}
PARENT_SHA = "41e733bbf2907aa820afb173d16ba844501e8704"


def references(w, fold, arm):
    if arm in ABLATIONS:
        return w/PAPER/"source"/arm, Path("/dev/shm/timeradar_history_paper_v1/source")/arm
    root=w/BASE[fold]/"source"/arm
    return root,root


def verify_source_arrays(data, old, fold):
    key, digest = ("source_records","sha256") if fold=="tep_smd" else ("source_arrays","numeric_sha256")
    for role,groups in data.items():
        expected=old[key][role]
        assert len(expected)==len(groups)==2
        for want,records in zip(expected,groups):
            assert len(want)==len(records)
            for meta,x in zip(want,records):
                assert array_hash(x)==meta[digest] and list(x.shape)==meta["shape"]


def inspect_240(w, fold, arm, plan_sha256):
    archive,state_root=references(w,fold,arm)
    receipt=read(archive/"receipt.json")
    assert receipt["plan_sha256"]==plan_sha256
    checkpoints={name:archive/name for name in ("selected.pt","select.json","curve.json")}
    assert receipt["steps"]==receipt["selected_step"]==PREFIX and sha(checkpoints["selected.pt"])==receipt["sha256"]
    state_path=state_root/"resume.pt"
    if not state_path.is_file():
        return checkpoints,None,"Archived optimizer state unavailable"
    state=torch.load(state_path,map_location="cpu",weights_only=True)
    moments=state.get("optimizer",{}).get("state",{})
    groups=state.get("optimizer",{}).get("param_groups",[])
    if not moments or not groups:
        return checkpoints,None,"Archived checkpoint lacks AdamW moments or groups"
    step_counts=sorted({int(x["step"].item()) for x in moments.values()})
    trainable={p for g in groups for p in g["params"]}
    assert state["step"]==PREFIX and step_counts==[PREFIX] and set(moments)==trainable
    assert all(g["lr"]==1e-4 and tuple(g["betas"])==(.9,.95) and g["eps"]==1e-8 for g in groups)
    selected=torch.load(checkpoints["selected.pt"],map_location="cpu",weights_only=True)
    assert selected["step"]==PREFIX and selected["arm"]==arm
    assert set(state["model"])==set(selected["model"])
    assert all(torch.equal(v,selected["model"][n]) for n,v in state["model"].items())
    assert state["curve"]==read(checkpoints["curve.json"]) and len(state["curve"])==PREFIX
    curve=read(checkpoints["select.json"])
    assert curve[:-1]==state["select"] and curve[-1]["step"]==PREFIX
    assert min(curve,key=lambda r:(r["copy"],r["step"]))["step"]==PREFIX
    return checkpoints,state_path,None


def prepare(w,out):
    torch.set_num_threads(1)
    out.mkdir(parents=True,exist_ok=False)
    (out/"logs").mkdir()
    folds={}
    for fold,arms in ARMS.items():
        root=out/fold
        root.mkdir()
        old_path=w/BASE[fold]/"contract.json"
        old=read(old_path)
        old_plan=w/BASE[fold]/"plans.npz"
        assert sha(old_plan)==old["plan_sha256"]
        data=pools(w) if fold=="tep_smd" else source_pools(w)
        verify_source_arrays(data,old,fold)
        rng=np.random.default_rng(np.random.SeedSequence(SEED).spawn(1)[0])
        plan=np.asarray([source_draws(data["fit"],rng,32) for _ in range(BUDGET)])
        with np.load(old_plan,allow_pickle=False) as previous:
            np.testing.assert_array_equal(plan[:PREFIX],previous["source"])
            selection=previous["select"]
        np.savez_compressed(root/"plans.npz",source=plan,select=selection)
        arm_info={arm:inspect_240(w,fold,arm,old["plan_sha256"]) for arm in arms}
        resume_all=all(info[1] is not None for info in arm_info.values())
        missing={arm:info[2] for arm,info in arm_info.items() if info[2]}
        binds={}
        for arm,(files,state,reason) in arm_info.items():
            link=dict(selected_sha256=sha(files["selected.pt"]),prior_select_sha256=sha(files["select.json"]),
                      prior_curve_sha256=sha(files["curve.json"]),state_sha256=sha(state) if state else None,
                      resumed=resume_all,missing_optimizer_reason=reason)
            binds[arm]=link
            if resume_all:
                dest=root/"parent240"/arm
                dest.mkdir(parents=True)
                shutil.copyfile(state,dest/"state.pt")
                shutil.copyfile(files["select.json"],dest/"select.json")
                shutil.copyfile(files["selected.pt"],dest/"selected.pt")
                dump(dest/"binding.json",link)
        new_plan=root/"plans.npz"
        dump(root/"contract.json",{**old,"source_steps":BUDGET,"plan_sha256":sha(new_plan),
             "source_select_steps":list(range(0,BUDGET+1,40)),"source_warmup":24})
        folds[fold]=dict(arms=list(arms),resumed_all=resume_all,missing_optimizer=missing,
            archived_contract_sha256=sha(old_path),archived_plan_sha256=sha(old_plan),
            new_plan_sha256=sha(new_plan),source_prefix_sha256=array_hash(plan[:PREFIX]),
            selection_sha256=array_hash(selection),checkpoints=binds)
        print("SEALED",fold,"continue_all",resume_all,flush=True)
    dump(out/"budget_contract.json",dict(budget=BUDGET,prefix=PREFIX,seed=SEED,
         parent_commit=PARENT_SHA,folds=folds,
         numerical_window_roles="SOURCE FIT and normal SOURCE SELECT only",
         python_torch=torch.__version__,cuda=torch.version.cuda,
         prior_public_metrics_sha256=sha(w/PAPER/"public_entity.csv"),
         prior_structure_metrics_sha256=sha(w/PAPER/"structure_entity.csv")))


def train(w,out,fold,arm):
    contract=read(out/"budget_contract.json")
    spec=contract["folds"][fold]
    root=out/fold
    assert arm in spec["arms"] and sha(root/"plans.npz")==spec["new_plan_sha256"]
    parent=root/"parent240"/arm if spec["resumed_all"] else None
    fit(w,root,arm,smd_fold=fold=="tep_hai",source_budget=contract["budget"],source_parent=parent)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","fit","score","probe"))
    p.add_argument("workspace",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--fold",choices=ARMS)
    p.add_argument("--arm")
    p.add_argument("--task")
    p.add_argument("--part",type=int,default=0)
    p.add_argument("--parts",type=int,default=1)
    a=p.parse_args()
    if a.action=="prepare":
        prepare(a.workspace,a.output)
    elif a.action=="fit":
        train(a.workspace,a.output,a.fold,a.arm)
    elif a.action=="score":
        path=a.output/a.fold/"source"/a.arm/"selected.pt"
        score_target(a.workspace,a.output,a.task,a.arm,"public",a.part,a.parts,checkpoint_path=path)
    else:
        torch.set_num_threads(1)
        controlled(a.workspace,a.output,a.task,source_root=a.output/"tep_smd"/"source")
