"""Bind the held-out source checkpoint and the two archived target adaptation plans."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .native_v_conditioning import sha, WEIGHT_SHA
from .timeradar_history_experiment import fit
from .timeradar_history_f import fit as fit_support
from .timeradar_history_paper import SMD, DEV, FROZEN, read, score_target
from .left_smd_source import source_pools
from .trajectory_experiment import dump


def prepare(w, out):
    out.mkdir(parents=True, exist_ok=True)
    source = w/SMD/"source/native"
    receipt = read(source/"receipt.json")
    assert sha(source/"selected.pt") == receipt["sha256"]
    assert receipt["plan_sha256"] == sha(w/SMD/"plans.npz")
    assert receipt["steps"] == receipt["selected_step"] == 240 and receipt["parent"] == WEIGHT_SHA
    with np.load(w/SMD/"plans.npz") as s, np.load(w/DEV/"plans.npz") as t:
        plans = {k:s[k] for k in ("replay","source","select")}
        plans.update({d:t[d] for d in ("PSM","SWAT")})
    (out/"source").mkdir(exist_ok=True)
    native = out/"source/native"
    if not native.exists():
        native.symlink_to(source, target_is_directory=True)
    assert native.resolve() == source.resolve()
    for domain in ("PSM","SWAT"):
        root = out/domain/"F_support_full_normal_block"
        root.parent.mkdir(exist_ok=True)
        if not root.exists():
            root.symlink_to(w/FROZEN/domain/root.name, target_is_directory=True)
        for f,k in (("plan.npz","plan_sha256"),("inputs.npz","inputs_sha256")):
            assert sha(root/f)==read(root/"support.json")[k]
    path=out/"plans.npz"
    if not path.exists():
        np.savez_compressed(path,**plans)
    with np.load(path) as p:
        for k,v in plans.items():
            np.testing.assert_array_equal(p[k],v)
    dump(out/"binding.json",dict(fold="TEP+HAI",native_source=receipt["sha256"],
         source_contract=sha(w/SMD/"contract.json"),source_plans=sha(w/SMD/"plans.npz"),
         target_plans=sha(w/DEV/"plans.npz"),composite_plan=sha(path)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","U","F","score"))
    p.add_argument("workspace",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--domain",choices=("PSM","SWAT"))
    p.add_argument("--mode",choices=("F","U"))
    p.add_argument("--part",type=int,default=0)
    p.add_argument("--parts",type=int,default=1)
    a=p.parse_args()
    torch.set_num_threads(1)
    w,out=a.workspace.resolve(),a.out.resolve()
    if a.action=="prepare":
        prepare(w,out)
    elif a.action=="U":
        fit(w,out,"native",a.domain,replay_pool=source_pools)
    elif a.action=="F":
        fit_support(w,out,a.domain,"native","source","full-normal-block")
    else:
        key="native" if a.mode=="U" else "F_native_full_normal_block"
        if all((out/a.domain/k/"receipt.json").is_file() for k in ("native","F_native_full_normal_block")):
            from .unified_lag_native_readout import score_pair
            score_pair(w,out,a.domain,a.part,a.parts)
        else:
            score_target(w,out/"native_readout"/a.mode,a.domain,"native","F",a.part,a.parts,
                         checkpoint_path=out/a.domain/key/"selected.pt",
                         identity=dict(source_fold="tep_hai",target_mode=a.mode))


if __name__=="__main__":
    main()
