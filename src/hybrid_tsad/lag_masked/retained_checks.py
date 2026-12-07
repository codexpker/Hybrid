"""Necessary same-view, frozen-function checks; never optimize a formal endpoint."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch

from .data import ROOT, Source, Target, digest, write
from .model import N, P, evaluation_masks
from .retained_model import RetainedIncrementDetector, source_view_components, state_digest

OUT = ROOT.parent / "lag_masked_retained_increment_v1"


def run(output=OUT / "checks.json"):
    from .engine import configure, load, model_path
    configure(2025)
    parent = model_path(2025, "full") / "selected.pt"
    source, cfg = load(parent)
    source.eval()
    retained = RetainedIncrementDetector(source).cuda().eval()
    src = Source()
    panels = {}
    for domain, name in enumerate(("TEP", "HAI")):
        rows = src.panel("select", domain, 32)[:2]
        panels[name] = torch.as_tensor(src.windows(domain, [r[0] for r in rows],
                          [r[1] for r in rows], "select"), device="cuda")
    target = Target("SWAT")
    panels["SWaT_U_FIT"] = target.get(target.plan["u"][0, :2])
    inputs = {k: dict(channels=v.shape[-1], windows=len(v),
                      tensor_sha256=__import__("hashlib").sha256(v.cpu().numpy().tobytes()).hexdigest())
              for k, v in panels.items()}
    zero = []
    tol = dict(atol=2e-5, rtol=2e-5)
    with torch.no_grad():
        for name, x in panels.items():
            mask = evaluation_masks(x.shape[-1], "cuda")[0][None].expand(len(x), -1, -1)
            a, b = source(x, mask, loss=False), retained(x, mask, loss=False)
            rec_error = float((a["reconstruction"]-b["reconstruction"]).abs().max())
            score_error = float((source.score(x)-retained.score(x)).abs().max())
            assert torch.allclose(a["reconstruction"], b["reconstruction"], **tol)
            assert torch.allclose(source.score(x), retained.score(x), **tol)
            # Check the one-encoder teacher shortcut against independent full
            # and bypass source views, rather than only using the shortcut.
            parts = source_view_components(source, x, mask, details=True)
            sf, info = source.view(x, mask, details=True)
            patches = x.transpose(1, 2).unflatten(-1, (N, P))
            hidden = source.encoder(patches.masked_fill(mask[..., None], 0),
                                    output_hidden_states=False).last_hidden_state
            sb = source.head(hidden)
            component_error = max(float((parts["full"]-sf).abs().max()),
                                  float((parts["base"]-sb).abs().max()))
            assert component_error < 1e-6
            zero.append(dict(panel=name, reconstruction_error=rec_error,
                             five_pair_score_error=score_error,
                             teacher_component_error=component_error))
    x = panels["HAI"]
    mask = evaluation_masks(x.shape[-1], "cuda")[0][None].expand(len(x), -1, -1)
    teacher_before = state_digest(retained.teacher)
    student_before = {n: p.detach().clone() for n, p in retained.student.named_parameters()}
    retained.train()
    assert retained.student.training and not retained.teacher.training
    assert not any(v.training for v in retained.teacher.modules())
    # The teacher's complete forward has no stochastic layer enabled and does
    # not consume either random stream, including when the student is training.
    cpu_rng = torch.get_rng_state().clone()
    gpu_rng = torch.cuda.get_rng_state().clone()
    delta_before = retained.source_increment(x, mask).clone()
    assert torch.equal(cpu_rng, torch.get_rng_state())
    assert torch.equal(gpu_rng, torch.cuda.get_rng_state())
    assert not delta_before.requires_grad
    opt = torch.optim.AdamW((p for p in retained.parameters() if p.requires_grad),
                           lr=1e-4, weight_decay=1e-4)
    ids = {id(p) for g in opt.param_groups for p in g["params"]}
    assert all(id(p) not in ids and not p.requires_grad for p in retained.teacher.parameters())
    grads = []
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        out = retained(x, mask)
        out["loss"].backward()
        group = {name: float(torch.sqrt(sum(p.grad.square().sum() for p in module.parameters()
                                          if p.grad is not None)))
                 for name, module in (("encoder", retained.student.encoder),
                                      ("head", retained.student.head))}
        assert all(v > 0 for v in group.values())
        assert all(p.grad is None for p in retained.teacher.parameters())
        torch.nn.utils.clip_grad_norm_((p for p in retained.parameters() if p.requires_grad),
                                      1., error_if_nonfinite=True)
        opt.step()
        grads.append(dict(step=step+1, **group))
    delta_after = retained.source_increment(x, mask)
    delta_error = float((delta_before-delta_after).abs().max())
    assert delta_error == 0
    teacher_after = state_digest(retained.teacher)
    assert teacher_before == teacher_after
    updates = {name: float(torch.sqrt(sum((p.detach()-student_before[n]).square().sum()
                  for n, p in retained.student.named_parameters() if n.startswith(name+"."))))
               for name in ("encoder", "head")}
    assert all(v > 0 for v in updates.values())
    retained.eval()
    # Only one view's hidden entries change. The other complement necessarily
    # has different visibility, so is deliberately not used in this test.
    hidden = x.transpose(1, 2).unflatten(-1, (N, P)).clone()
    hidden[mask] += 17.
    changed = hidden.flatten(-2).transpose(1, 2)
    with torch.no_grad():
        pa, ia = retained.view(x, mask, details=True)
        pb, ib = retained.view(changed, mask, details=True)
    isolation = {k: float((ia[k].float()-ib[k].float()).abs().max())
                 for k in ("base", "source_base", "source_full", "source_delta", "alpha", "attention", "legal")}
    isolation["prediction"] = float((pa-pb).abs().max())
    assert max(isolation.values()) == 0
    # A real change in the student function must reach the final formal score.
    with torch.no_grad():
        post = retained.score(x)
        pre = source.score(x)
    functional_change = float((post-pre).abs().max())
    assert functional_change > 0
    state = retained.state_dict()
    restored = RetainedIncrementDetector(copy.deepcopy(source)).cuda().eval()
    restored.load_state_dict(state)
    with torch.no_grad():
        reload_error = float((restored.score(x)-post).abs().max())
    assert reload_error == 0
    witness = dict(parent_checkpoint=str(parent), parent_sha256=digest(parent),
        parent_selected_step=cfg["step"], model_type=retained.model_type,
        zero_step=zero, tensor_inputs=inputs,
        frozen_increment_before_after_max_error=delta_error,
        teacher_before=teacher_before, teacher_after=teacher_after,
        teacher_parameters_excluded_from_optimizer=True, teacher_gradients_absent=True,
        teacher_eval_RNG_cpu_unchanged=True, teacher_eval_RNG_cuda_unchanged=True,
        student_group_gradients=grads, student_group_update_l2=updates,
        hidden_truth_intervention=isolation, updated_formal_score_max_change=functional_change,
        checkpoint_reload_score_max_error=reload_error,
        same_preprocessing_and_window192=True, same_eval_masks_five_pairs=True,
        score_availability="Window endpoint only; original QUERY axis unchanged",
        no_labels_read=True, no_formal_training_trajectory_modified=True,
        computation=retained.computation_contract())
    write(output, witness)
    print(__import__("json").dumps(witness), flush=True)
    return witness


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT / "checks.json")
    run(parser.parse_args().output)
