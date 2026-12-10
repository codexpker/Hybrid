"""Fixed source fit and public Z for the triggered receiver-conditioned revision."""

import argparse
import itertools
from pathlib import Path
import time

import torch

from . import engine as E
from .data import Source, Target, digest, tasks, write
from .model import evaluation_masks, mask_pair
from .range_confirmation import job_name, worker
from .range_restoration import RUN, RangeExperiment, read
from .receiver_conditioned import ReceiverConditioned
from .receiver_visibility import BANKS, ROOT, direct_receiver

ARM = "C_receiver_conditioned"
SEED = 2025


class Revision(RangeExperiment):
    def endpoint(self, arm, stage, task=None):
        if (arm, stage, task) != (ARM, "source", None):
            raise ValueError((arm, stage, task))
        return ROOT / "models" / arm / stage

    def bank(self, arm, task, stage):
        return ROOT / "banks" / str(SEED) / arm / task / stage

    def model(self, arm):
        if arm != ARM:
            raise ValueError(arm)
        return ReceiverConditioned()


REVISION = Revision()


def gradient(model, loss):
    return torch.autograd.grad(loss, tuple(model.parameters()))


def compare(model, other, batch, mask):
    recon = direct_receiver(other, batch, mask)
    expected = other.outputs(batch, recon, loss=True)
    actual = model(batch, mask)
    for key in ("reconstruction", "mse", "contrast", "loss", "score"):
        torch.testing.assert_close(actual[key], expected[key], atol=5e-6, rtol=2e-5)
    fast, direct = gradient(model, actual["loss"]), gradient(other, expected["loss"])
    for a, b in zip(fast, direct, strict=True):
        torch.testing.assert_close(a, b, atol=5e-6, rtol=3e-4)
    mutation = batch.clone()
    mutation[:, :, 0] += 100 * mask[:, 0].repeat_interleave(16, dim=-1)
    with torch.no_grad():
        edited = model.reconstruct(mutation, mask)
        native = model.reconstruct(batch, mask)
        torch.testing.assert_close(edited[:, 0][mask[:, 0]], native[:, 0][mask[:, 0]], atol=0, rtol=0)
        torch.testing.assert_close(model.score(batch),
            torch.stack([model(batch, m[None].expand(len(batch), -1, -1), loss=False)["score"]
                         for m in evaluation_masks(batch.shape[-1], batch.device)]).mean(0), atol=2e-6, rtol=2e-6)
    return dict(reconstruction=float((actual["reconstruction"]-recon).abs().max().detach()),
                gradient=max(float((a-b).abs().max()) for a, b in zip(fast, direct, strict=True)),
                own_hidden_isolation_exact=True)


def preflight():
    trigger = read(ROOT / "diagnosis" / "receipt.json")
    assert trigger["enter"] and trigger["checkpoint"] == digest(RUN.checkpoint("C", "Z"))
    E.configure(SEED)
    source = Source()
    plan, identity = source.schedule(SEED, "extend", 4000, 16)
    native, _ = E.load(RUN.checkpoint("C", "Z"))
    base, _ = E.load(RUN.checkpoint("A", "Z"))
    model = REVISION.model(ARM).cuda().eval()
    model.load_state_dict(native.state_dict())
    native.eval()
    base.eval()
    checks, timing = [], []
    for domain in (0, 1):
        x = torch.as_tensor(source.windows(domain, plan[f"id{domain}"][0, :4],
                                           plan[f"end{domain}"][0, :4]), device="cuda")
        check = x[:2, :, :8].contiguous()
        mask = mask_pair(len(check), check.shape[-1], device=check.device)
        checks.append(compare(model, native, check, mask))
        # Pure MMA has no cross-channel computation. Full source width witness
        # on one sample; all parameter gradients use exactly the same objective.
        sample = x[:1]
        mask_a = mask_pair(len(sample), sample.shape[-1], device=sample.device)
        expected = base(sample, mask_a)
        actual = base.outputs(sample, direct_receiver(base, sample, mask_a), loss=True)
        torch.testing.assert_close(expected["reconstruction"], actual["reconstruction"], atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(expected["loss"], actual["loss"], atol=2e-6, rtol=2e-6)
        for a, b in zip(gradient(base, expected["loss"]), gradient(base, actual["loss"]), strict=True):
            torch.testing.assert_close(a, b, atol=5e-6, rtol=3e-4)
        model(x)["loss"].backward()
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(3):
            model(x)["loss"].backward()
            model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        timing.append(dict(domain=domain, channels=x.shape[-1], micro_batch=4,
                           forward_backward_seconds=(time.perf_counter()-start)/3,
                           cuda_peak_bytes=torch.cuda.max_memory_allocated()))
    infer = []
    for name in ("PSM", "SWAT", "machine-1-1"):
        target = Target(name)
        lo = target.panels["public"][0]
        x = target.get(range(lo, lo + 32))
        for label, obj in (("C", native), ("receiver", model)):
            with torch.inference_mode():
                obj.score(x)
                torch.cuda.synchronize()
                start = time.perf_counter()
                obj.score(x)
                torch.cuda.synchronize()
            infer.append(dict(task=name, model=label, channels=x.shape[-1], batch=32,
                              five_mask_windows_s=32/(time.perf_counter()-start)))
    write(ROOT / "preflight.json", dict(source_plan=identity,
          parent_warm=digest(E.model_path(SEED, "base", "warm") / "selected.pt"),
          reuse_A=digest(RUN.checkpoint("A", "Z")), frozen_C=trigger["checkpoint"],
          checks=checks, train_timing=timing, inference=infer, code=E.CODE_SHA))


def jobs():
    ready = ROOT / "preflight.json"
    trained = REVISION.endpoint(ARM, "source") / "done.json"
    yield ("fit", SEED, ARM, "source", None), trained, ready
    for task in tasks():
        yield ("score", SEED, ARM, "Z", task), REVISION.bank(ARM, task, "Z") / "receipt.json", trained
    for arm in ("A", "C", "group_mean", ARM):
        yield ("mechanism", SEED, arm, "Z", None), ROOT / "mechanisms" / arm / "receipt.json", trained


def dispatch(action, seed, arm, mode, task):
    if action == "fit":
        E.train_source(seed, arm, experiment=REVISION)
    elif action == "score":
        E.score_target(seed, arm, mode, task, batch=32, experiment=REVISION, public_only=True)
    else:
        from .mechanism import run
        from .range_u_repeat import RepeatRun

        redirect = REVISION if arm == ARM else RepeatRun(SEED)
        run(seed, arm, checkpoint=redirect.checkpoint(arm, "Z"), output=ROOT / "mechanisms" / arm,
            banks=tuple((bank, first, platform, 384) for bank, first, platform in BANKS))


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
