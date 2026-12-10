"""Run matched A/C adaptation repeats and the fixed within-group mean control."""

import argparse
import hashlib
import itertools
from dataclasses import dataclass
from pathlib import Path

import torch

from . import engine as E
from .data import Source, Target, digest, tasks, write
from .model import LAGS, MaskedDetector, evaluation_masks, group_mean_values, mask_pair
from .projection_rng import preserve_normal_dropout_rng
from .range_confirmation import ConfirmationRun, job_name, tensor_equal, worker
from .range_restoration import RUN, read

ROOT = Path("results/lag_masked_range_u_repeat_v1")
SEEDS = (2025, 2026, 2027)
ARMS = ("A", "C")
CONTROL = "group_mean"


@dataclass(frozen=True)
class RepeatRun(ConfirmationRun):
    def endpoint(self, arm, stage, task=None):
        if stage == "source" and arm in ARMS:
            return super().endpoint(arm, stage, task)
        name = stage if task is None else f"{stage}_{task}"
        return ROOT / "models" / str(self.seed) / arm / name

    def bank(self, arm, task, stage):
        return ROOT / "banks" / str(self.seed) / arm / task / stage

    def model(self, arm):
        if arm == CONTROL:
            return MaskedDetector(CONTROL, restore_range=True)
        return super().model(arm)

    def verify_warm(self, path):
        if self.seed == 2025:
            RUN.verify_warm(path)
        else:
            super().verify_warm(path)


def raw_group_mean(value, visibility):
    """Small exact full-pattern reference, used only by the preflight."""
    output = value.clone()
    batches, channels, patches, lags, _ = visibility.shape
    for batch, patch, lag in itertools.product(range(batches), range(patches), range(lags)):
        groups = {}
        for channel in range(channels):
            bits = tuple(visibility[batch, channel, patch, lag].tolist())
            if any(bits):
                groups.setdefault(bits, []).append(channel * lags + lag)
        for keys in groups.values():
            output[batch, patch, :, keys] = value[batch, patch, :, keys].mean(1, keepdim=True)
    return output


def check_readout(native, grouped, x):
    mask = evaluation_masks(x.shape[-1], x.device)[0][None].expand(len(x), -1, -1)
    visible = (~mask).repeat_interleave(16, dim=-1)
    visibility = visible[:, :, grouped.read.index] & grouped.read.inside[None, None, :, :, None]
    torch.manual_seed(1332)
    shape = (len(x), 12, 4, x.shape[-1] * len(LAGS), 16)
    values = torch.randn(shape, device=x.device, requires_grad=True)
    reference = raw_group_mean(values, visibility.cpu())
    result = group_mean_values(values, visibility)
    torch.testing.assert_close(result, reference, atol=1e-6, rtol=1e-6)
    witness = torch.randn_like(values)
    fast_grad = torch.autograd.grad((result * witness).sum(), values)[0]
    ref_grad = torch.autograd.grad((reference * witness).sum(), values)[0]
    torch.testing.assert_close(fast_grad, ref_grad, atol=1e-6, rtol=1e-6)
    modified = x + mask.repeat_interleave(16, dim=-1).transpose(1, 2) * 100
    with torch.no_grad():
        expected = native(x, mask, loss=False)
        actual = grouped(x, mask, loss=False)
        torch.testing.assert_close(actual["reconstruction"], expected["reconstruction"], atol=0, rtol=0)
        torch.testing.assert_close(actual["score"], expected["score"], atol=0, rtol=0)
        # Use a nonzero output map in the copy so isolation tests the whole branch.
        grouped.read.output.weight.copy_(torch.eye(64, device=x.device))
        orig, a = grouped.view(x, mask, details=True)
        edit, b = grouped.view(modified, mask, details=True)
        torch.testing.assert_close(orig, edit, atol=0, rtol=0)
        for key in ("alpha", "attention", "delta"):
            torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
        hidden = a["encoded"]
        zeros = torch.zeros_like(visible)
        empty = grouped.read(hidden, x.transpose(1, 2), zeros)
        assert not empty.count_nonzero()
    grouped.zero_grad(set_to_none=True)
    grouped(x, mask)["loss"].backward()
    grads = {name: float(layer.weight.grad.norm()) for name, layer in
             (("query", grouped.read.query), ("key", grouped.read.key), ("value", grouped.read.value))}
    assert min(grads.values()) > 0
    return dict(group_max_error=float((result - reference).detach().abs().max()),
                gradient_max_error=float((fast_grad - ref_grad).abs().max()),
                zero_initial_exact=True, isolation_exact=True, all_invalid_zero=True, gradients=grads)


def check_masks(seed, run, source, plan, target):
    model, _ = E.load(run.checkpoint("C", "Z"))
    model.eval()
    step = 997
    traces = []
    for with_target in (False, True):
        if with_target:
            torch.manual_seed(seed * 1000000 + step * 10)
            E.fit_batch(model, target.get(target.plan["u"][step]), 1., eval_training=True)
            model.zero_grad(set_to_none=True)
        source_masks = []
        for domain in (0, 1):
            torch.manual_seed(seed * 1000000 + step * 10 + domain + 1)
            x = torch.as_tensor(source.windows(domain, plan[f"id{domain}"][step],
                                               plan[f"end{domain}"][step]), device="cuda")
            for j in (0, 4):
                batch = x[j:j + 4]
                mask = mask_pair(len(batch), batch.shape[-1], device=batch.device)
                source_masks.append(mask.cpu())
                if j == 0:
                    preserve_normal_dropout_rng(model, batch, mask)
        traces.append(source_masks)
    assert all(torch.equal(a, b) for a, b in zip(*traces, strict=True))
    return hashlib.sha256(torch.cat([m.flatten() for m in traces[0]]).numpy().tobytes()).hexdigest()


def preflight():
    from .range_confirmation import ROOT as OLD_ROOT
    from .range_restoration import ROOT as FIRST_ROOT

    source = Source()
    legacy = {2025: read(FIRST_ROOT / "published" / "identity.json")["jobs"]}
    legacy.update({seed: read(OLD_ROOT / "published" / "identity.json")["new_jobs"] for seed in SEEDS[1:]})
    targets = {}
    for name in tasks():
        target = Target(name)
        assert target.plan["u"].shape == (2000, 16)
        targets[name] = dict(numeric=target.identity["numeric"], plan=target.identity["plan"],
                             query=target.panels["query"])
    assert len(targets) == 30
    witness_target = Target("machine-1-6")
    anchors = {}
    for seed in SEEDS:
        _, extend = source.schedule(seed, "extend", 4000, 16)
        plan, adapt = source.schedule(seed, "adapt", 2000, 8)
        run = RepeatRun(seed)
        warm = E.model_path(seed, "base", "warm") / "selected.pt"
        run.verify_warm(warm)
        warm_packet = torch.load(warm, map_location="cpu", weights_only=True)
        fitted = {}
        for arm in ARMS:
            path = run.checkpoint(arm, "Z")
            job = f"fit_{arm}_source" if seed == 2025 else f"fit_{seed}_{arm}_source"
            old = legacy[seed][job]
            assert old == read(path.with_name("done.json"))
            assert digest(path) == old["selected_sha"] and old["plan"] == extend
            assert old["parent"] == str(warm)
            fitted[arm] = old["selected_sha"]
        initial = torch.load(run.endpoint("C", "source") / "initial.pt", map_location="cpu", weights_only=True)
        assert initial["parent"] == str(warm) and initial["plan"] == extend and not initial["optimizer"]["state"]
        E.configure(seed)
        group = run.model(CONTROL)
        status = group.load_state_dict(warm_packet["model"], strict=False)
        assert not status.unexpected_keys and all(k.startswith("read.") for k in status.missing_keys)
        assert tensor_equal(group.state_dict(), initial["model"])
        anchors[str(seed)] = dict(warm=digest(warm), extend_plan=extend, adapt_plan=adapt, Z=fitted,
                                 C_initial=digest(run.endpoint("C", "source") / "initial.pt"))
        if seed == 2025:
            native = run.model("C").cuda().eval()
            native.load_state_dict(initial["model"])
            sample = witness_target.get(witness_target.plan["u"][0, :1])[:, :, :8]
            readout = check_readout(native, group.cuda().eval(), sample)
        else:
            anchors[str(seed)]["matched_source_mask_sha"] = check_masks(seed, run, source, plan, witness_target)
    write(ROOT / "preflight.json", dict(anchors=anchors, targets=targets, readout=readout, code=E.CODE_SHA))


def jobs():
    ready = ROOT / "preflight.json"
    fits = [(seed, arm, "U", task) for task in tasks()
            for seed, arm in itertools.product(SEEDS[1:], ARMS)]
    source = [(seed, CONTROL, "source", None) for seed in SEEDS]
    shared = [(seed, arm, "S", None) for seed, arm in itertools.product(SEEDS[1:], ARMS)]
    for row in itertools.chain(source, shared, fits):
        seed, arm, mode, task = row
        yield ("fit", *row), RepeatRun(seed).endpoint(arm, mode, task) / "done.json", ready
    for task in tasks():
        for seed in SEEDS:
            run = RepeatRun(seed)
            yield (("score", seed, CONTROL, "Z", task), run.bank(CONTROL, task, "Z") / "receipt.json",
                   run.endpoint(CONTROL, "source") / "done.json")
        for seed, arm, mode in itertools.product(SEEDS[1:], ARMS, ("U", "S")):
            run = RepeatRun(seed)
            yield (("score", seed, arm, mode, task), run.bank(arm, task, mode) / "receipt.json",
                   run.endpoint(arm, mode, None if mode == "S" else task) / "done.json")
    for seed, arm in itertools.product(SEEDS, ("C", CONTROL)):
        run = RepeatRun(seed)
        yield (("mechanism", seed, arm, "Z", None), ROOT / "mechanisms" / str(seed) / arm / "receipt.json",
               run.endpoint(arm, "source") / "done.json")


def dispatch(action, seed, arm, mode, task):
    run = RepeatRun(seed)
    if action == "fit" and mode == "source":
        E.train_source(seed, arm, experiment=run)
    elif action == "fit":
        E.train_target(seed, arm, mode, task, experiment=run)
    elif action == "score":
        E.score_target(seed, arm, mode, task, batch=64, experiment=run)
    else:
        from .range_read_visibility import run as measure

        measure(seed, arm, run.checkpoint(arm, "Z"), ROOT / "mechanisms" / str(seed) / arm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "worker", "fit", "score", "mechanism"))
    parser.add_argument("seed", nargs="?", type=int)
    parser.add_argument("arm", nargs="?")
    parser.add_argument("mode", nargs="?")
    parser.add_argument("task", nargs="?")
    args = parser.parse_args()
    if args.action == "preflight":
        preflight()
    elif args.action == "worker":
        worker(args.seed, root=ROOT, schedule=jobs, module=__spec__.name)
    else:
        dispatch(args.action, args.seed, args.arm, args.mode, args.task)
