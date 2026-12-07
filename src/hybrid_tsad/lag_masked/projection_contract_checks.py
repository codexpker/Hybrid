"""CPU-only design checks on fresh synthetic batches; no formal training/data.

python -m hybrid_tsad.lag_masked.projection_contract_checks --output <json>
Two discarded Adam steps test reachability; no trained checkpoint is produced.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import torch
from torch import nn

from .model import MaskedDetector, mask_pair, W
from .projection_contract import (current_copy, refresh_copy, reconstruct,
    source_fourier_proposals, projection_terms, normal_source_objective,
    mixed_target_objective)


def digest(model):
    h = hashlib.sha256()
    for name, x in model.state_dict().items():
        h.update(name.encode()); h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def group_grads(model):
    groups = dict(encoder=[], order=[], read=[], head=[])
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        key = "order" if name.startswith("read.order") else name.split(".")[0]
        groups[key].append(p.grad.detach().square().sum())
    return {k: float(torch.stack(v).sum().sqrt()) if v else 0. for k, v in groups.items()}


def run():
    started = time.perf_counter()
    torch.set_num_threads(1); torch.manual_seed(73012025)
    g = torch.Generator().manual_seed(7342125)
    t = torch.arange(W).float()[None, :, None]
    x = .3 * torch.sin(t / 8) + .1 * torch.randn(2, W, 3, generator=g)
    x = x + torch.tensor([0., .2, -.15])[None, None]
    mask = mask_pair(2, 3, g)
    model = MaskedDetector("full").train()
    snapshot = current_copy(model)
    frozen_before = digest(snapshot)
    with torch.no_grad():
        model.eval()
        original = model(x, mask, loss=False)
        merged = reconstruct(model, x, mask)
        merge_error = float((merged - original["reconstruction"].flatten(-2).transpose(1, 2)).abs().max())
        original_score = model.score(x).clone()
    assert merge_error == 0
    unchanged_hash = digest(model)
    normal_source_objective(model, snapshot, x, mask, g, .05)
    with torch.no_grad():
        score_after_loss_only = model.score(x)
    loss_only_score_error = float((score_after_loss_only-original_score).abs().max())
    assert unchanged_hash == digest(model) and loss_only_score_error == 0

    # Hidden intervention is view-specific. The complementary view legitimately
    # observes these values; the complete merged projection is not held fixed.
    changed = x.transpose(1, 2).unflatten(-1, (12, 16)).clone()
    changed[mask] += 100.
    changed = changed.flatten(-2).transpose(1, 2)
    with torch.no_grad():
        a, da = model.view(x, mask, details=True)
        b, db = model.view(changed, mask, details=True)
        hidden_error = float((a - b).abs().max())
        alpha_error = float((da["alpha"] - db["alpha"]).abs().max())
        attention_error = float((da["attention"] - db["attention"]).abs().max())
    assert max(hidden_error, alpha_error, attention_error) == 0

    # Snapshot weights do not train, but its input MUST have a derivative.
    v = x.clone().requires_grad_(True)
    frozen_out = reconstruct(snapshot, v, mask)
    input_grad = torch.autograd.grad(frozen_out.square().mean(), v)[0]
    assert input_grad.norm() > 0 and not any(p.grad is not None for p in snapshot.parameters())

    # Exact scalar chain checks, independently of the large network.
    a = torch.tensor(.7, requires_grad=True); b = torch.tensor(.2, requires_grad=True)
    z = torch.tensor(1.8); u = a*z+b
    v = a.detach()*u+b.detach()
    idem_g = torch.autograd.grad((u-v).abs(), (a, b), retain_graph=True)
    w = a*u.detach()+b
    tight_g = torch.autograd.grad(-(u.detach()-w).abs(), (a, b))
    torch.testing.assert_close(torch.stack(idem_g), torch.tensor([.54, .3]))
    torch.testing.assert_close(torch.stack(tight_g), torch.tensor([1.46, 1.]))

    model.train(); before = digest(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    # This is NOT a SOURCE FIT estimate. It is an explicit synthetic test scalar.
    test_source_fit_mse = .05
    grads = []; times = []
    for step in range(2):
        refresh_copy(snapshot, model)
        assert digest(snapshot) == digest(model)
        copied_hash = digest(snapshot)
        opt.zero_grad(set_to_none=True)
        begin = time.perf_counter()
        out = normal_source_objective(model, snapshot, x, mask, g, test_source_fit_mse)
        out["loss"].backward()
        grads.append(group_grads(model))
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        assert all(p.grad is None and not p.requires_grad for p in snapshot.parameters())
        assert digest(snapshot) == copied_hash
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step(); times.append(time.perf_counter()-begin)
    assert digest(model) != before
    assert all(grads[-1][key] > 0 for key in grads[-1])
    assert model.training and not snapshot.training
    with torch.no_grad():
        model.eval()
        reconstruction_shift = float((reconstruct(model, x, mask)-merged).abs().max())
        score_shift = float((model.score(x)-original_score).abs().max())
        model.train()
    assert reconstruction_shift > 0 and score_shift > 0

    # Mixed target has no original-observation reconstruction/contrast target.
    opt.zero_grad(set_to_none=True); refresh_copy(snapshot, model)
    target = mixed_target_objective(model, snapshot, x, mask, test_source_fit_mse)
    target["loss"].backward()
    target_grads = group_grads(model)
    assert all(target_grads[key] > 0 for key in target_grads)
    assert float(target["tight"].detach()) >= -float(target["cap"])-1e-7
    assert all(p.grad is None for p in snapshot.parameters())

    # Fixed cap cannot reward increasing current target/source reconstruction MSE.
    proposed_scale = torch.tensor(.05, requires_grad=True)
    cap_test = mixed_target_objective(model, snapshot, x, mask, proposed_scale)
    assert not cap_test["cap"].requires_grad
    assert torch.autograd.grad(cap_test["loss"], proposed_scale, allow_unused=True)[0] is None
    zero_reference = mixed_target_objective(model, snapshot, x, mask, 0.)
    assert abs(float(zero_reference["cap"])-1e-6) < 1e-12

    # Counterexamples: algebraic idempotence/tightness alone accept both maps.
    z = torch.randn(2, 8, generator=g)
    identity = z; identity_twice = z
    constant = torch.zeros_like(z); constant_twice = torch.zeros_like(z)
    assert (identity-identity_twice).abs().mean() == 0
    assert (constant-constant_twice).abs().mean() == 0
    constant_normal_mse = float((z-constant).square().mean())
    assert constant_normal_mse > 0

    # No formal optimizer, weights, banks, data readers or run queue are used.
    return dict(scope="fresh synthetic CPU batch only; NOT detection or source learning evidence",
        parent="9759d4405743ddd8d7db6c0ec6e5dc8bde84d723", formal_jobs_launched=0,
        formal_checkpoints_written=0, target_labels_read=False, device="cpu",
        torch=torch.__version__, python=platform.python_version(), synthetic_shape=list(x.shape),
        discarded_synthetic_updates=2, test_cap_permission="arbitrary positive synthetic scalar, not source calibration",
        original_merged_reconstruction_max_error=merge_error,
        original_five_mask_score_finite=bool(torch.isfinite(original_score).all()),
        loss_only_zero_update_score_error=loss_only_score_error,
        two_discarded_updates_reconstruction_max_change=reconstruction_shift,
        two_discarded_updates_score_max_change=score_shift,
        hidden_view_prediction_error=hidden_error, hidden_view_alpha_error=alpha_error,
        hidden_view_attention_error=attention_error, frozen_input_gradient_norm=float(input_grad.norm()),
        frozen_parameters_no_gradient=True, snapshot_hash_before=frozen_before,
        snapshot_equals_current_at_refresh=True, snapshot_fixed_within_step=True,
        scalar_idem_gradient=[float(x) for x in idem_g], scalar_tight_gradient=[float(x) for x in tight_g],
        normal_source_gradient_groups=grads, mixed_target_gradient_groups=target_grads,
        current_model_function_updated=digest(model)!=before,
        fixed_cap_has_no_gradient=True, tight_bound_verified=True,
        zero_source_reference_floor_verified=True,
        identity_constraint_zero=True, constant_constraint_zero=True,
        constant_real_normal_mse=constant_normal_mse,
        zero_constraints_are_NOT_normality_guarantees=True,
        synthetic_source_step_seconds=times, CPU_process_wall_seconds=time.perf_counter()-started)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--output", required=True)
    args = parser.parse_args(); report = run()
    report["checked_code_sha256"] = {
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ("projection_contract.py", "projection_contract_checks.py", "model.py")}
    p = Path(args.output); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
