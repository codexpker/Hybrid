"""Matched post-read controls and the separate synchronous time control. One common public score per window."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import time

import pandas as pd
import torch

from . import engine as E
from .data import Source, tasks, digest, write
from .model import MaskedDetector
from .range_confirmation import ConfirmationRun, tensor_equal
from .range_restoration import RUN, RangeExperiment, read
from .range_restoration_results import score_metrics

ROOT = Path("results/lag_masked_range_norm_v1")
ARMS = ("l2", "layer_norm")
JOBS = [(s, a) for s in (2025, 2026, 2027) for a in ARMS]


def archive(seed):
    return RUN if seed == 2025 else ConfirmationRun(seed)


@dataclass(frozen=True)
class NormRun(RangeExperiment):
    seed: int

    def endpoint(self, arm, stage, task=None):
        assert stage == "source" and arm in ARMS
        return ROOT / "models" / str(self.seed) / arm / stage

    def bank(self, arm, task, stage):
        return ROOT / "banks" / str(self.seed) / arm / task / stage

    def model(self, arm):
        return MaskedDetector("full", post_norm=arm)

    def verify_warm(self, path):
        archive(self.seed).verify_warm(path)


@dataclass(frozen=True)
class SyncRun(NormRun):
    def endpoint(self, arm, stage, task=None):
        assert arm == "sync_time" and stage == "source"
        return SYNC / "models" / str(self.seed) / arm / stage

    def bank(self, arm, task, stage):
        return SYNC / "banks" / str(self.seed) / arm / task / stage

    def model(self, arm):
        assert arm == "sync_time"
        return MaskedDetector(arm, restore_range=True)


SYNC = Path("results/lag_masked_range_factor_v1")
SYNC_JOBS = [(s,"sync_time") for s in (2025,2026,2027)]


GLOBAL = Path("results/lag_masked_global_order_v1")
GLOBAL_JOBS = [(s, "global_order") for s in (2025, 2026, 2027)]


class GlobalRun(NormRun):
    def endpoint(self, arm, stage, task=None):
        assert arm == "global_order" and stage == "source"
        return GLOBAL / "models" / str(self.seed) / arm / stage

    def bank(self, arm, task, stage):
        return GLOBAL / "banks" / str(self.seed) / arm / task / stage

    def model(self, arm):
        assert arm == "global_order"
        return MaskedDetector(arm, restore_range=True)


def common_initial(new, old):
    assert new["read.theta"].shape == () and new["read.theta"].item() == 0
    assert tensor_equal({k: v for k, v in new.items() if k != "read.theta"},
                        {k: v for k, v in old.items() if not k.startswith("read.order.")})


def check_order(model, old, seed):
    from .model import evaluation_masks
    ref = MaskedDetector("full", restore_range=True).eval()
    ref.load_state_dict(old)
    model.eval()
    n = sum(p.numel() for p in model.parameters())
    full = sum(p.numel() for p in ref.parameters())
    assert full - n == 2112
    x = torch.randn(2,192,5)
    mask = evaluation_masks(5)[0].expand(2,-1,-1)
    with torch.no_grad():
        model.read.output.weight.copy_(torch.eye(64))
        ref.read.output.weight.copy_(model.read.output.weight)
        hidden = x.transpose(1,2).unflatten(-1,(12,16)).clone()
        hidden[mask] += 100.
        y, info = model.view(x, mask, details=True)
        altered, test = model.view(hidden.flatten(-2).transpose(1,2), mask, details=True)
        assert (info["alpha"] == .5).all() and torch.equal(y,altered)
        for key in ("alpha","delta","attention","legal","encoded"):
            assert torch.equal(info[key], test[key])
        for theta in (1., 0.):
            model.read.theta.fill_(theta)
            out = model(x, mask)
            expect = ref(x, mask, alpha_override=model.read.theta.sigmoid().item())
            for key in ("score", "reconstruction", "loss"):
                assert torch.equal(out[key], expect[key])
    loss = model(x,mask)["loss"]
    grad, = torch.autograd.grad(loss, model.read.theta)
    assert torch.isfinite(grad) and grad != 0
    return dict(seed=seed, global_parameters=n, full_parameters=full,
                initial_order=.5, active_projection_probe_gradient=float(grad),
                same_order_exact=True, hidden_invariant=True)


def verify(root=ROOT, queue=JOBS, kind=NormRun):
    source = Source()
    for seed, arm in queue:
        E.configure(seed)
        run = kind(seed)
        warm = E.model_path(seed, "base", "warm") / "selected.pt"
        run.verify_warm(warm)
        parent = archive(seed).endpoint("C", "source")
        old = torch.load(parent/"initial.pt", map_location="cpu", weights_only=True)
        model = run.model(arm)
        model.load_state_dict(torch.load(warm, map_location="cpu", weights_only=True)["model"], strict=False)
        if kind is GlobalRun:
            common_initial(model.state_dict(), old["model"])
            root.mkdir(parents=True, exist_ok=True)
            write(root/f"check_{seed}.json", check_order(model, old["model"], seed))
        else:
            assert tensor_equal(old["model"], model.state_dict())
        _, plan = source.schedule(seed, "extend", 4000, 16)
        assert plan == old["plan"] and not old["optimizer"]["state"]
        assert read(parent/"done.json")["selected_sha"] == digest(parent/"selected.pt")
        if kind is SyncRun:
            # Compare against a zero-order intervention on the original lag-zero read.
            from .model import LAGS, evaluation_masks
            ref = MaskedDetector("lag0", restore_range=True).eval()
            ref.load_state_dict(model.state_dict())
            model.eval()
            # Test with a live, nonzero read on disposable verification copies only.
            with torch.no_grad():
                model.read.output.weight.copy_(torch.eye(64))
                ref.read.output.weight.copy_(model.read.output.weight)
                x = torch.randn(2,192,5)
                mask = evaluation_masks(5)[0].expand(2,-1,-1)
                y, info = model.view(x,mask,details=True)
                baseline,_ = ref.view(x,mask,alpha_override=0.)
                assert torch.equal(y,baseline) and not info["alpha"].any()
                att = info["attention"].unflatten(-1,(5,len(LAGS)))
                assert not att[...,1:].any()
                assert att[...,0].gt(0).sum(-1).max() > 1
        print(seed, arm, digest(warm), plan, flush=True)


def worker(index, root=ROOT, queue=JOBS, kind=NormRun):
    # Independent workers atomically claim one fit or one score. A score is
    # released only after its selected checkpoint and receipt have been sealed.
    claims = root/"claims"
    claims.mkdir(exist_ok=True, parents=True)
    names = sorted(tasks(), key=lambda t: (t != "SWAT", t != "PSM", t))
    assert len(names) == 30
    while True:
        ready = []
        todo = []
        for seed, arm in queue:
            run = kind(seed)
            path = run.endpoint(arm, "source")
            if not (path/"done.json").exists():
                todo.append((seed, arm, None))
            else:
                ready.extend((seed, arm, task) for task in names
                             if not (run.bank(arm, task, "Z")/"receipt.json").exists())
        if not ready and not todo:
            break
        for seed, arm, task in todo + sorted(ready, key=lambda row: names.index(row[2])):
            lock = claims/f"{seed}_{arm}_{task or 'source'}"
            try:
                lock.mkdir()
            except FileExistsError:
                continue
            run = kind(seed)
            print(index, seed, arm, task, flush=True)
            if task is None:
                E.train_source(seed, arm, experiment=run)
            else:
                E.score_target(seed, arm, "Z", task, batch=64, experiment=run, public_only=True)
            break
        else:
            time.sleep(15)


def collect(root=ROOT, queue=JOBS, kind=NormRun):
    ref = Path("results/lag_masked_range_confirmation_v1")
    axes = {(r.task, r.panel): (r.start, r.stop, r.positives)
            for r in pd.read_csv(ref/"axis_registry.csv").itertuples()}
    rows, jobs = [], []
    for seed, arm in queue:
        run = kind(seed)
        path = run.endpoint(arm, "source")
        meta = read(path/"done.json")
        old = archive(seed).endpoint("C", "source")
        initial, previous = [torch.load(p/"initial.pt", map_location="cpu", weights_only=True)
                             for p in (path, old)]
        if kind is GlobalRun:
            common_initial(initial["model"], previous["model"])
            for record in (initial, previous):
                assert not record["optimizer"]["state"]
            groups = [[{k:v for k,v in g.items() if k != "params"}
                       for g in record["optimizer"]["param_groups"]] for record in (initial, previous)]
            assert groups[0] == groups[1]
        else:
            assert tensor_equal(initial["model"], previous["model"])
            assert initial["optimizer"] == previous["optimizer"]
        assert initial["plan"] == previous["plan"]
        curve = read(path/"curve.json")
        assert [e["step"] for e in curve] == list(range(0, 4001, 200))
        assert meta["selected"] == min(curve, key=lambda e: e["select"])["step"]
        assert digest(path/"selected.pt") == meta["selected_sha"]
        rows.append(dict(**meta, warm=digest(Path(meta["parent"])), initial=digest(path/"initial.pt"),
                         code=initial["code"]))
        for task in tasks():
            bank = run.bank(arm, task, "Z")
            assert read(bank/"receipt.json")["parent"] == meta["selected_sha"]
            jobs.append((bank, axes, {}))
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = pd.DataFrame([row for group in pool.map(score_metrics, jobs) for row in group])
    assert len(results) == 30*len(queue) and not results.duplicated(["arm", "task", "seed"]).any()
    results.to_csv(root/"entity.csv", index=False)
    pd.DataFrame(rows).to_csv(root/"identity.csv", index=False)
    print("Verified", len(results), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("command", choices=["verify", "worker", "collect"])
    cli.add_argument("--index", type=int)
    arms = cli.add_mutually_exclusive_group()
    arms.add_argument("--sync-time", action="store_true")
    arms.add_argument("--global-order", action="store_true")
    args = cli.parse_args()
    group = (SYNC, SYNC_JOBS, SyncRun) if args.sync_time else ()
    if args.global_order:
        group = (GLOBAL, GLOBAL_JOBS, GlobalRun)
    if args.command == "worker":
        worker(args.index, *group)
    elif args.command == "verify":
        verify(*group)
    else:
        collect(*group)
