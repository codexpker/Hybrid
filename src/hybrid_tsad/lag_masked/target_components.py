"""Target-only objective deletion from the sealed context-repair raw Z."""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import context_repair_run as R
from .context_repair_run import C, E
from .data import Source, Target, digest, gather, write
from .retained_model import state_digest

ROOT = Path("results/lag_masked_target_components_v1")
PARENT_SHA = "e1800cd21a4bc91735848ef3ecacf969e002602ee70e6089d39d16bfa46bfe20"
SETTINGS = {
    "PSM_U": ("PSM", "U", "raw_U_PSM_q"),
    "SWAT_U": ("SWAT", "U", "raw_U_SWAT_q"),
    "SWAT_N": ("SWAT", "N", "raw_N_SWAT"),
}
ARMS = tuple(itertools.product(SETTINGS, ("10", "01")))
STEPS = (0, 200, 1000, 2000)


def checkpoint(setting, arm, step):
    return ROOT / "models" / (setting + "_" + arm) / f"step{step:04d}.pt"


class Plan:
    def __init__(self, setting, source=None):
        self.task, self.mode, self.reference = SETTINGS[setting]
        self.source = source or Source()
        self.source_plan, source_sha = self.source.schedule(R.SEED, "adapt", 2000, 8)
        self.target = Target(self.task)
        self.tau, _ = R.thresholds()
        self.normal_fit = self.normal_plan = None
        target_sha = self.target.identity["plan"]
        if self.mode == "N":
            self.normal_fit, _ = self.target.normal()
            self.normal_plan = np.random.default_rng(7012025).integers(
                191, len(self.normal_fit), size=(2000, 16))
            target_sha = R.C_hash(self.normal_plan)
        self.metadata = dict(parent=str(R.weights("raw")), parent_sha=PARENT_SHA,
                             plan=source_sha, target_plan=target_sha, task=self.task,
                             mode=self.mode, seed=R.SEED, repair=False, tau_in=self.tau, tau_out=None)
        old = R.read(R.folder(self.reference) / "done.json")
        shared = R.read(R.folder("raw_S") / "done.json")
        if any(old[k] != v for k, v in self.metadata.items()):
            raise ValueError(("Archive plan mismatch", self.reference, self.metadata, old))
        if shared["plan"] != source_sha or shared["parent_sha"] != PARENT_SHA:
            raise ValueError("Shared S did not use the registered raw parent and replay plan")

    def batch(self, step):
        target = (gather(self.normal_fit, self.normal_plan[step]) if self.mode == "N"
                  else self.target.get(self.target.plan["u"][step]))
        replay = [R.source_batch(self.source, self.source_plan, domain, step) for domain in range(2)]
        return target, replay


def optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)


def objective(model, opt, plan, step, arm, *, trace=None, batch=None):
    """One logical step, executing the original microbatch order and replay."""
    opt.zero_grad(set_to_none=True)
    target, replay = plan.batch(step) if batch is None else batch
    parts = {}
    if arm != "00":
        torch.manual_seed(R.SEED * 1000000 + step * 10)
        parts["target"] = R.fit_batch(
            model, target, False, plan.tau, normal=False, weight=1.,
            inner_seed=88000000 + 100 * step, preserve_outer=True,
            target_terms=None if arm == "legacy" else tuple(map(int, arm)),
            trace=None if trace is None else trace.setdefault("target", []))
    for domain, source_batch in enumerate(replay):
        key = f"source{domain}"
        torch.manual_seed(R.SEED * 1000000 + step * 10 + domain + 1)
        parts[key] = R.fit_batch(
            model, source_batch, False, plan.tau, normal=True, weight=.5,
            inner_seed=89000000 + 100 * step + 10 * domain, preserve_outer=True,
            trace=None if trace is None else trace.setdefault(key, []))
    return parts


def update(model, opt):
    grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True))
    opt.step()
    return grad


def start_model(path=None):
    path = path or R.weights("raw")
    model, saved = R.open_model(path)
    return model, optimizer(model), saved


def gradients(model):
    return {name: value.grad.detach().clone() if value.grad is not None else None
            for name, value in model.named_parameters()}


def max_gradient_difference(first, second):
    assert first.keys() == second.keys()
    errors = []
    for name in first:
        a, b = first[name], second[name]
        assert (a is None) == (b is None), name
        if a is not None:
            errors.append(float((a - b).abs().max()))
    return max(errors, default=0.)


def state_difference(a, b):
    assert a.keys() == b.keys()
    return max(float((a[key] - b[key]).abs().max()) if a[key].is_floating_point()
               else float(not torch.equal(a[key], b[key])) for key in a)


def preflight():
    E.configure(R.SEED)
    if digest(R.weights("raw")) != PARENT_SHA:
        raise ValueError("Expected sealed raw selected, not warm, R0 or raw final")
    source = Source()
    results = {}
    tolerance = 2e-6
    for setting in SETTINGS:
        plan = Plan(setting, source)
        batch = plan.batch(0)
        original, orig_opt, parent = start_model()
        previous = R.folder(plan.reference) / "initial.pt"
        archived = torch.load(previous, map_location="cpu", weights_only=True)
        assert all(torch.equal(parent["model"][k], v) for k, v in archived["model"].items())
        assert archived["optimizer"] == orig_opt.state_dict()
        original_trace = {}
        ref = objective(original, orig_opt, plan, 0, "legacy", trace=original_trace, batch=batch)
        ref_grad = gradients(original)
        ref_clip = update(original, orig_opt)
        candidate, candidate_opt, _ = start_model()
        candidate_trace = {}
        new = objective(candidate, candidate_opt, plan, 0, "11", trace=candidate_trace, batch=batch)
        grad_error = max_gradient_difference(ref_grad, gradients(candidate))
        candidate_clip = update(candidate, candidate_opt)
        adam_error = state_difference(original.state_dict(), candidate.state_dict())
        assert original_trace == candidate_trace
        assert ref["source0"] == new["source0"] and ref["source1"] == new["source1"]
        loss_error = abs(ref["target"]["risk"] - new["target"]["risk"])
        assert max(loss_error, grad_error, adam_error, abs(ref_clip - candidate_clip)) <= tolerance
        target, _ = batch
        model, opt, _ = start_model()
        torch.manual_seed(R.SEED * 1000000)
        x = target[:R.MICRO]
        mask = R.mask_pair(len(x), x.shape[-1], device=x.device)
        out = C.forward(model, x, mask, C.priorities(mask, 88000000), plan.tau)
        direct = {}
        times = {}
        for arm, expected in (("10", (1., 0.)), ("01", (0., .005))):
            terms = tuple(map(int, arm))
            values = torch.autograd.grad(R.target_component_loss(out, terms),
                                         (out["mse"], out["patch"]), allow_unused=True, retain_graph=True)
            direct[arm] = [float(g) if g is not None else 0. for g in values]
            np.testing.assert_allclose(direct[arm], expected, rtol=0, atol=1e-9)
            trace = {}
            torch.cuda.synchronize()
            start = time.perf_counter()
            single = objective(model, opt, plan, 0, arm, trace=trace, batch=batch)
            torch.cuda.synchronize()
            times[arm] = time.perf_counter() - start
            assert single["source0"] == ref["source0"] and single["source1"] == ref["source1"]
            assert trace == original_trace
            zero = checkpoint(setting, arm, 0)
            if not zero.exists():
                E.save(zero, model, opt, 0, **plan.metadata, component_arm=arm)
            saved = torch.load(zero, map_location="cpu", weights_only=True)
            assert all(torch.equal(parent["model"][name], value) for name, value in saved["model"].items())
            assert saved["optimizer"] == archived["optimizer"]
        results[setting] = dict(**plan.metadata, loss_max=loss_error, gradient_max=grad_error,
                                adamw_update_max=adam_error, original_clip_norm=ref_clip,
                                new_clip_norm=candidate_clip, direct_loss_derivatives=direct,
                                mask_trace=original_trace, profiling_seconds=times,
                                prior_initial_sha=digest(previous), state_sha=state_digest(model),
                                endpoint_initial={arm: digest(checkpoint(setting, arm, 0))
                                                  for arm in ("10", "01")})
    write(ROOT / "preflight.json", dict(parent_sha=PARENT_SHA, tolerance=tolerance,
                                      model_parameters=sum(p.numel() for p in model.parameters()),
                                      settings=results, code=E.CODE_SHA,
                                      target_labels_read=False))
    print(json.dumps(results, indent=2), flush=True)


def train(setting, arm):
    E.configure(R.SEED)
    witness = R.read(ROOT / "preflight.json")
    assert witness["parent_sha"] == PARENT_SHA and digest(R.weights("raw")) == PARENT_SHA
    plan = Plan(setting)
    zero = checkpoint(setting, arm, 0)
    assert digest(zero) == witness["settings"][setting]["endpoint_initial"][arm]
    folder = zero.parent
    if (folder / "done.json").exists():
        return
    numbered = [path for s in STEPS for path in (checkpoint(setting, arm, s),) if path.exists()]
    latest = folder / "latest.pt"
    candidates = numbered + ([latest] if latest.exists() else [])
    states = [(p, torch.load(p, map_location="cpu", weights_only=True)["step"]) for p in candidates]
    resume, _ = max(states, key=lambda pair: pair[1])
    model, opt, saved = start_model(resume)
    meta = dict(**plan.metadata, component_arm=arm)
    assert all(saved[k] == v for k, v in meta.items())
    opt.load_state_dict(saved["optimizer"])
    start = time.perf_counter() - saved.get("elapsed", 0.)
    for step in range(saved["step"], 2000):
        parts = objective(model, opt, plan, step, arm)
        grad = update(model, opt)
        completed = step + 1
        if completed % 100 == 0 or completed == 1:
            elapsed = time.perf_counter() - start
            row = dict(step=completed, seconds=elapsed, grad=grad, parts=parts)
            if completed in STEPS:
                E.save(checkpoint(setting, arm, completed), model, opt, completed, **meta, elapsed=elapsed)
            E.save(latest, model, opt, completed, **meta, elapsed=elapsed)
            with (folder / "fit.jsonl").open("a") as handle:
                handle.write(json.dumps(row) + "\n")
            print(json.dumps(dict(setting=setting, arm=arm, **row)), flush=True)
    final = checkpoint(setting, arm, 2000)
    write(folder / "done.json", dict(**meta, steps=2000, state_sha=state_digest(model),
          checkpoints={str(step): digest(checkpoint(setting, arm, step)) for step in STEPS},
          final_sha=digest(final), seconds=time.perf_counter() - start, target_labels_read=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "fit"))
    parser.add_argument("setting", nargs="?", choices=SETTINGS)
    parser.add_argument("arm", nargs="?", choices=("10", "01"))
    args = parser.parse_args()
    if args.action == "preflight":
        preflight()
    else:
        train(args.setting, args.arm)


if __name__ == "__main__":
    main()
