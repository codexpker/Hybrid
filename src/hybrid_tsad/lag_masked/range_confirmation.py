"""Run the fixed source-seed repeats and SMD target confirmation."""

import argparse
from dataclasses import dataclass
import itertools
from pathlib import Path
import sys
import time

import numpy as np
import torch

from . import engine as E
from .data import Source, Target, digest, tasks, write
from .model import mask_pair
from .projection_rng import preserve_normal_dropout_rng
from .range_restoration import ARMS, RUN as ARCHIVED, RangeExperiment, read

ROOT = Path("results/lag_masked_range_confirmation_v1")
SEEDS = (2026, 2027)
F_COHORT = (
    "machine-1-6", "machine-1-7", "machine-1-8", "machine-2-4", "machine-2-5",
    "machine-3-1", "machine-3-2", "machine-3-4", "machine-3-5", "machine-3-9",
)
WARM = {
    2026: "90feaee1b1a8418d501ec5297402bd6ded160ff4e54b7cb4b840ea060841d385",
    2027: "33be70537994b20c6cf6a5eb037b4cee99f73bb0b3bf524436e928c1e6bc98ca",
}


@dataclass(frozen=True)
class ConfirmationRun(RangeExperiment):
    seed: int

    def endpoint(self, arm, stage, task=None):
        if self.seed == 2025 and stage in ("source", "S"):
            return ARCHIVED.endpoint(arm, stage, task)
        return ROOT / "models" / str(self.seed) / arm / (stage if task is None else f"{stage}_{task}")

    def bank(self, arm, task, stage):
        return ROOT / "banks" / str(self.seed) / arm / task / stage

    def verify_warm(self, path):
        meta = read(path.with_name("done.json"))
        assert path == E.model_path(self.seed, "base", "warm") / "selected.pt"
        assert meta["selected_sha"] == digest(path) == WARM[self.seed]
        assert (meta["seed"], meta["arm"], meta["stage"], meta["steps"]) == (self.seed, "base", "warm", 4000)


def machines():
    rows = sorted(name for name in tasks() if name.startswith("machine-"))
    assert len(rows) == 28 and set(F_COHORT) <= set(rows)
    return rows


def target_fits():
    for name in machines():
        for arm in ("A", "C"):
            yield (2025, arm, "U", name)
        if name in F_COHORT:
            for arm, mode in itertools.product(("A", "C"), ("F", "normal_support")):
                yield (2025, arm, mode, name)
            yield (2025, "C", "scratch_F", name)


def tensor_equal(left, right):
    return left.keys() == right.keys() and all(torch.equal(left[k], right[k]) for k in left)


def verify_assets():
    source = Source()
    archive = Path("results/lag_masked_range_restoration_v1")
    previous = read(archive / "published" / "identity.json")
    lineage = {}
    for seed in SEEDS:
        run = ConfirmationRun(seed)
        warm = E.model_path(seed, "base", "warm") / "selected.pt"
        run.verify_warm(warm)
        packet = torch.load(warm, map_location="cpu", weights_only=True)
        assert packet["step"] == read(warm.with_name("done.json"))["selected"]
        _, plan = source.schedule(seed, "extend", 4000, 16)
        old_full = E.model_path(seed, "full") / "initial.pt"
        registered = torch.load(old_full, map_location="cpu", weights_only=True)
        assert registered["parent"] == str(warm) and registered["plan"] == plan
        states = {}
        for arm in ("B", "C"):
            E.configure(seed)
            model = run.model(arm)
            missing, unexpected = model.load_state_dict(packet["model"], strict=False)
            assert not unexpected and set(missing) == set(model.state_dict()) - set(packet["model"])
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            assert not optimizer.state_dict()["state"]
            states[arm] = model.state_dict()
        assert tensor_equal(states["B"], states["C"]) and tensor_equal(states["B"], registered["model"])
        lineage[str(seed)] = dict(warm=digest(warm), selected_step=packet["step"], plan=plan,
                                 archived_full_initial=digest(old_full), identical_B_C_initial=True,
                                 optimizer_fresh=True)
    cohort = {}
    for name in machines():
        target = Target(name)
        assert target.identity["eligible"] == (name in F_COHORT)
        role = dict(eligible=target.identity["eligible"], query=target.panels["query"],
                    numeric_sha=target.identity["numeric"], original_plan=target.identity["plan"])
        if name in F_COHORT:
            old = read(E.model_path(2025, "full", "F", name) / "done.json")
            assert old["support_qualification"] == target.f_qualification
            assert target.f_qualification["legal_W192_normal_ends"] == 321
            role["support"] = target.f_qualification
        cohort[name] = role
    plan_data, adapt_plan = source.schedule(2025, "adapt", 2000, 8)
    anchors = {}
    for arm in ("A", "C"):
        model_folder = ARCHIVED.endpoint(arm, "source")
        shared = ARCHIVED.endpoint(arm, "S")
        z_path, s_path = ARCHIVED.checkpoint(arm, "Z"), ARCHIVED.checkpoint(arm, "S")
        old_z = previous["jobs"][f"fit_{arm}_source"]
        old_s = previous["jobs"][f"fit_{arm}_S"]
        assert digest(z_path) == old_z["selected_sha"] == old_s["reference_z"]
        assert digest(s_path) == old_s["checkpoint"]
        assert old_s == read(shared / "done.json")
        assert old_s["plan"] == adapt_plan and old_s["steps"] == 2000 and not old_s["target_labels_read"]
        initial = torch.load(shared / "initial.pt", map_location="cpu", weights_only=True)
        z = torch.load(z_path, map_location="cpu", weights_only=True)
        assert tensor_equal(initial["model"], z["model"]) and not initial["optimizer"]["state"]
        group = initial["optimizer"]["param_groups"][0]
        assert (group["lr"], group["weight_decay"]) == (1e-4, 1e-4)
        old_f = previous["jobs"][f"fit_{arm}_F_PSM"]
        assert old_f["rank_scale"] == read(model_folder / "rank_scale.json")["scale"]
        anchors[arm] = dict(Z=digest(z_path), S=digest(s_path), source_plan=adapt_plan,
                            optimizer_fresh=True, rank_scale=old_f["rank_scale"])
    return source, plan_data, dict(source=lineage, adapt_plan=adapt_plan, cohort=cohort, anchors=anchors)


def mask_witness(source, plan, record):
    """Replay fixed source micro masks with and without a preceding mixed-target forward."""
    target = Target(F_COHORT[0])
    sample_step = 997
    witnesses = {}
    for arm in ("A", "C"):
        model, _ = E.load(ARCHIVED.checkpoint(arm, "Z"))
        model.eval()
        traces = []
        for use_target in (False, True):
            if use_target:
                torch.manual_seed(2025 * 1000000 + sample_step * 10)
                E.fit_batch(model, target.get(target.plan["u"][sample_step]), 1., eval_training=True)
                model.zero_grad(set_to_none=True)
            source_masks = []
            for domain in (0, 1):
                torch.manual_seed(2025 * 1000000 + sample_step * 10 + domain + 1)
                x = torch.as_tensor(source.windows(domain, plan[f"id{domain}"][sample_step],
                                                  plan[f"end{domain}"][sample_step]), device="cuda")
                for j in (0, 4):
                    batch = x[j:j+4]
                    m = mask_pair(len(batch), batch.shape[-1], device=batch.device)
                    source_masks.append(m.cpu())
                    if j == 0:
                        preserve_normal_dropout_rng(model, batch, m)
            traces.append(source_masks)
        assert all(torch.equal(a,b) for a,b in zip(*traces, strict=True))
        import hashlib
        witnesses[arm] = hashlib.sha256(torch.cat([v.flatten() for v in traces[0]]).numpy().tobytes()).hexdigest()
    record["same_U_S_masks"] = dict(step=sample_step, task=target.task, hashes=witnesses)


def preflight():
    source, plan, identity = verify_assets()
    mask_witness(source, plan, identity)
    write(ROOT / "preflight.json", identity)


def job_name(job):
    action,seed,arm,mode,task = job
    return "_".join(v for v in (action,str(seed),arm,mode,task) if v is not None)


def jobs():
    ready = ROOT / "preflight.json"
    src = [("fit", seed, arm, "source", None) for seed,arm in itertools.product(SEEDS,ARMS)]
    fits = [("fit", *args) for args in target_fits()]
    # Interleave the independent branches so that 2025 SMD learning starts
    # alongside the repeats. Source and target priority rotate across devices.
    for a,b in itertools.zip_longest(src,fits):
        for job in (a,b):
            if job is None:
                continue
            _,seed,arm,mode,task = job
            yield job,ConfirmationRun(seed).endpoint(arm,mode,task)/"done.json",ready
    for name in tasks():
        for seed,arm in itertools.product(SEEDS,ARMS):
            run = ConfirmationRun(seed)
            yield ("score",seed,arm,"Z",name),run.bank(arm,name,"Z")/"receipt.json",run.endpoint(arm,"source")/"done.json"
    run = ConfirmationRun(2025)
    for seed,arm,mode,task in target_fits():
        yield ("score",seed,arm,mode,task),run.bank(arm,task,mode)/"receipt.json",run.endpoint(arm,mode,task)/"done.json"
    for task,arm in itertools.product(machines(),("A","C")):
        yield ("score",2025,arm,"S",task),run.bank(arm,task,"S")/"receipt.json",ready
    optional_ready = ROOT / "analysis.ready"
    for task in tasks():
        yield ("permute",2025,"C","Z",task),ROOT/"permutation"/task/"receipt.json",optional_ready
    for seed,arm in itertools.product(SEEDS,("A","B","C")):
        run = ConfirmationRun(seed)
        dest = ROOT/"mechanisms"/str(seed)/arm/"receipt.json"
        yield ("mechanism",seed,arm,"Z",None),dest,run.endpoint(arm,"source")/"done.json"


def worker(device, *, root=ROOT, schedule=jobs, module=__spec__.name):
    import fcntl
    import os
    import subprocess

    queue = root/"queue"
    queue.mkdir(parents=True, exist_ok=True)
    listed = tuple(schedule())
    with (queue/f"GPU{device}.lock").open("a+") as card:
        fcntl.flock(card, fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            for job,output,need in listed:
                name=job_name(job)
                fail=queue/(name+".failed.json")
                if output.exists() or fail.exists() or not need.exists():
                    continue
                with (queue/(name+".lock")).open("a+") as lock:
                    try:
                        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if output.exists() or fail.exists():
                        continue
                    start=time.time()
                    rec=dict(job=name,gpu=device,pid=os.getpid(),started=start)
                    write(queue/f"GPU{device}.json",rec)
                    with (queue/(name+".log")).open("a") as log:
                        result=subprocess.run([sys.executable,"-m",module,
                            *[str(x) for x in job if x is not None]],stdout=log,stderr=subprocess.STDOUT)
                    done=dict(**rec,seconds=time.time()-start,returncode=result.returncode,produced=output.exists())
                    write(queue/(name+".run.json"),done)
                    if result.returncode or not output.exists():
                        write(fail,done)
                break
            else:
                write(queue/f"GPU{device}.json",dict(job=None,gpu=device,pid=os.getpid()))
                if all(output.exists() for _,output,_ in listed):
                    return
                time.sleep(10)


def dispatch(action,seed,arm,mode,task):
    run=ConfirmationRun(seed)
    if action=="fit" and mode=="source":
        E.train_source(seed,arm,experiment=run)
    elif action=="fit":
        E.train_target(seed,arm,mode,task,experiment=run)
    elif action=="score":
        E.score_target(seed,arm,mode,task,batch=64,experiment=run)
    elif action=="mechanism":
        from .mechanism import run as mechanism
        mechanism(seed,arm,checkpoint=run.checkpoint(arm,"Z"),output=ROOT/"mechanisms"/str(seed)/arm)
    else:
        from .range_confirmation_permutation import score
        score(task)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("preflight","worker","fit","score","mechanism","permute"))
    parser.add_argument("seed",nargs="?",type=int)
    parser.add_argument("arm",nargs="?")
    parser.add_argument("mode",nargs="?")
    parser.add_argument("task",nargs="?")
    args=parser.parse_args()
    if args.action=="preflight":
        preflight()
    elif args.action=="worker":
        worker(args.seed)
    else:
        dispatch(args.action,args.seed,args.arm,args.mode,args.task)
