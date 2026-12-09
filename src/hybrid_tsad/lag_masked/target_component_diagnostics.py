"""Label-free scoring and fixed-panel diagnostics for the component experiment."""

import argparse
import time

import numpy as np
import torch

from . import context_repair_results
from .context_repair_run import C, E, ROOT as ARCHIVE, frozen_mask, read, source_windows, weights
from .data import Target, digest, gather, write
from .model import evaluation_masks
from .retained_model import source_view_components
from .retained_swap import local_components
from .target_components import (ROOT, SETTINGS, STEPS, Plan, checkpoint, objective,
                                start_model, update)


def merged_predictions(model, x, mask):
    view = source_view_components(model, x, mask)
    complement = source_view_components(model, x, ~mask)
    return {key: torch.where(mask[..., None], view[key], complement[key])
            for key in ("base", "full", "delta")}


@torch.inference_mode()
def score_batch(model, x, tau, verify=False):
    actual = C.patches(x)
    scores = []
    for mask in evaluation_masks(x.shape[-1], x.device):
        prediction = merged_predictions(model, x, mask[None].expand(len(x), -1, -1))
        embedding = model.encoder.patch_embedding
        full = local_components(embedding, actual, prediction["full"])
        base = local_components(embedding, actual, prediction["base"])
        scores.append(dict(**full, base=base["score"],
                           delta_abs=prediction["delta"][:, :, -1, -1].abs().mean(1)))
    result = {key: torch.stack([row[key] for row in scores]).mean(0) for key in scores[0]}
    if verify:
        reference = C.score(model, x, tau, False)
        error = float((result["score"] - reference).abs().max())
        assert error <= 2e-6, error
    else:
        error = None
    return {key: value.cpu().numpy() for key, value in result.items()}, error


@torch.inference_mode()
def score(setting, arm):
    task = SETTINGS[setting][0]
    target = Target(task)
    query_start, query_stop = target.panels["query"]
    name = setting + "_" + arm
    path = checkpoint(setting, arm, 2000)
    model, _, _ = start_model(path)
    tau = read(path.parent / "done.json")["tau_in"]
    batch = 64
    start = time.perf_counter()
    arrays = {}
    error = 0.
    witness_points = 0
    for index in range(query_start, query_stop, batch):
        ends = np.arange(index, min(query_stop, index + batch))
        values, err = score_batch(model, target.get(ends), tau, verify=index in (query_start,
                                  query_start + (query_stop - query_start) // (2 * batch) * batch)
                                  or ends[-1] == query_stop - 1)
        if err is not None:
            witness_points += len(ends)
            error = max(error, err)
        for key, vector in values.items():
            arrays.setdefault(key, []).append(vector)
        completed = ends[-1] - query_start + 1
        if completed % (batch * 256) == 0 or completed == query_stop - query_start:
            elapsed = time.perf_counter() - start
            print(f"{name} QUERY {completed}/{query_stop-query_start} "
                  f"{completed/elapsed:.1f} windows/s", flush=True)
    arrays = {key: np.concatenate(values) for key, values in arrays.items()}
    assert all(len(value) == query_stop - query_start and np.isfinite(value).all()
               for value in arrays.values())
    dest = ROOT / "score" / name
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "scores.npz", **{name + "_query": arrays.pop("score")})
    np.savez_compressed(dest / "diagnostic_scores.npz", **arrays)
    write(dest / "receipt.json", dict(name=name, task=task, variant="target_components_" + name,
          seed=2025, parent=digest(path), bank=digest(dest / "scores.npz"),
          diagnostic_bank=digest(dest / "diagnostic_scores.npz"),
          input=dict(target.identity, panels={"query": target.panels["query"]}),
          calibration=digest(ARCHIVE / "calibration.json"),
          window=192, mask_pairs=5, available="window endpoint only",
          replayed_exact_formula_max_error=error, replayed_points=witness_points,
          score_batch=batch, seconds=time.perf_counter() - start, development_exposure=True))


def mechanism(setting, arm):
    name = setting + "_" + arm
    start = time.perf_counter()
    context_repair_results.mechanism(name, checkpoint=checkpoint(setting, arm, 2000),
                                     output_root=ROOT)
    # The compatible runner uses a plural directory. The queue receipt is a
    # stable job entry that records elapsed time without changing that bank.
    dest = ROOT / "mechanism" / name / "receipt.json"
    write(dest, dict(**read(ROOT / "mechanisms" / name / "receipt.json"),
                     seconds=time.perf_counter() - start))


def parameter_group(name):
    if name.startswith("encoder.patch_embedding."):
        return "patch_embedding"
    return name.split(".", 1)[0]


@torch.no_grad()
def parameter_distance(first, second, field="parameter"):
    groups = {}
    for (name, value), (other_name, reference) in zip(first.named_parameters(), second.named_parameters(),
                                                      strict=True):
        assert name == other_name
        acc = groups.setdefault(parameter_group(name), [])
        acc.append((value - reference).square().sum())
    return [{"group": group, field + "_l2": float(torch.stack(squares).sum().sqrt())}
            for group, squares in groups.items()]


@torch.inference_mode()
def panel_rows(model, parent, plan):
    def compare_panel(batches):
        rows = []
        for x, mask in batches:
            pred = merged_predictions(model, x, mask)
            ref = merged_predictions(parent, x, mask)
            actual = C.patches(x)
            out = C.forward(model, x, mask, C.priorities(mask, 12238), plan.tau, inner=True)
            assert float((pred["full"] - out["reconstruction"]).abs().max()) <= 2e-6
            scores = local_components(model.encoder.patch_embedding, actual, pred["full"])
            base_scores = local_components(model.encoder.patch_embedding, actual, pred["base"])
            rows.append((len(x), dict(
                L_rec=float(out["mse"]), L_patch=float(out["patch"]),
                outer_L0=float(out["outer_l0"]), inner_mse=float(out["inner"]),
                base_mse=float((actual - pred["base"]).square().mean()),
                base_rms_change=float((pred["base"] - ref["base"]).square().mean()),
                delta_rms_change=float((pred["delta"] - ref["delta"]).square().mean()),
                prediction_rms_change=float((pred["full"] - ref["full"]).square().mean()),
                mean_delta_absolute=float(pred["delta"].abs().mean()),
                end_absolute=float(scores["absolute"].mean()),
                end_cosine=float(scores["cosine"].mean()),
                end_score=float(scores["score"].mean()),
                end_base_bypass=float(base_scores["score"].mean()))))
        pooled = {key: float(np.average([row[key] for _, row in rows], weights=[n for n, _ in rows]))
                  for key in rows[0][1]}
        for key in ("base_rms_change", "delta_rms_change", "prediction_rms_change"):
            pooled[key] = pooled[key] ** .5
        return dict(windows=sum(n for n, _ in rows), **pooled)

    def source_batches(role, domain):
        members = plan.source.panel(role, domain)
        for i in range(0, len(members), 4):
            x = source_windows(plan.source, domain, members[i:i+4], role)
            yield x, frozen_mask(x, 704100 + domain * 10000 + i)

    for role in ("fit", "select"):
        for domain, name in enumerate(("TEP", "HAI")):
            yield dict(panel=name + "_" + role, **compare_panel(source_batches(role, domain)))

    def target_batches(values):
        ends = np.linspace(191, len(values) - 1, min(256, len(values) - 191)).astype("int64")
        for i in range(0, len(ends), 4):
            x = gather(values, ends[i:i+4])
            yield x, frozen_mask(x, 890111 + i)

    fit, select = plan.target.normal()
    yield dict(panel=plan.task + "_known_normal_fit", **compare_panel(target_batches(fit)))
    yield dict(panel=plan.task + "_known_normal_select", **compare_panel(target_batches(select)))


@torch.inference_mode()
def fixed_function(model, x, tau):
    mask = frozen_mask(x, 401726)
    pred = merged_predictions(model, x, mask)
    formal, _ = score_batch(model, x, tau)
    return dict(**pred, score=torch.as_tensor(formal["score"], device=x.device))


def one_step(plan, path, trial_step, origin, x):
    """Four disposable branches from one real checkpoint and AdamW state."""
    initial, _, saved = start_model(path)
    before_function = fixed_function(initial, x, plan.tau)
    models, functions, rows = {}, {}, []
    batch = plan.batch(trial_step)
    attach = dict(checkpoint_sha=digest(path), checkpoint_step=saved["step"],
                  shifted_batch_plan_step=trial_step, real_saved_adam_state=True)
    for arm in ("00", "10", "01", "11"):
        model, opt, state = start_model(path)
        opt.load_state_dict(state["optimizer"])
        parts = objective(model, opt, plan, trial_step, arm, batch=batch)
        clip_norm = update(model, opt)
        models[arm] = model
        functions[arm] = fixed_function(model, x, plan.tau)
        rows.extend(dict(**attach, arm=arm, left=arm, right="initial", clip_norm_before=clip_norm,
                         source_risk=np.mean([parts["source0"]["risk"], parts["source1"]["risk"]]),
                         target_risk=parts.get("target", {}).get("risk"), **row)
                    for row in parameter_distance(model, initial))
    for left, right in (("10", "00"), ("01", "00"), ("11", "01"), ("11", "10"), ("11", "00")):
        fn = {key + "_rms_between": float((functions[left][key] - functions[right][key]).square().mean().sqrt())
              for key in before_function}
        rows.extend(dict(**attach, arm=left, left=left, right=right, **fn, **row)
                    for row in parameter_distance(models[left], models[right], "update_difference"))
    return [dict(origin=origin, **row) for row in rows]


def diagnose(setting, arm):
    E.configure(2025)
    name = setting + "_" + arm
    plan = Plan(setting)
    raw, _, _ = start_model()
    normal, _ = plan.target.normal()
    ends = np.linspace(191, len(normal)-1, 16).astype("int64")
    x = gather(normal, ends)
    snapshots = [(arm, checkpoint(setting, arm, step)) for step in STEPS]
    if arm == "10":
        snapshots.extend((key, weights(name)) for key, name in (("00", "raw_S"), ("11", plan.reference)))
    normal_rows, param_rows, adam_rows = [], [], []
    function_probes = {"ends": ends}
    start = time.perf_counter()
    for origin, path in snapshots:
        model, _, saved = start_model(path)
        info = dict(setting=setting, endpoint=origin, step=saved["step"], sha=digest(path))
        normal_rows.extend(dict(**info, **row) for row in panel_rows(model, raw, plan))
        param_rows.extend(dict(**info, **row) for row in parameter_distance(model, raw))
        for key, values in fixed_function(model, x, plan.tau).items():
            function_probes[f"{origin}_{saved['step']}_{key}"] = values.cpu().numpy()
        if saved["step"] in (200, 1000) or origin in ("00", "11"):
            # Planned next batch for new intermediate snapshots. The archived
            # final states have no historical next batch, so replay index 0.
            step = saved["step"] if saved["step"] < 2000 else 0
            adam_rows.extend(dict(setting=setting, **row) for row in one_step(plan, path, step, origin, x))
    folder = ROOT / "diagnose" / name
    folder.mkdir(parents=True, exist_ok=True)
    function_bank = folder / "normal_function_probe.npz"
    np.savez_compressed(function_bank, **function_probes)
    write(folder / "receipt.json",
          dict(endpoint=name, seconds=time.perf_counter() - start, normal=normal_rows,
               parameters=param_rows, adam_counterfactual=adam_rows, target_labels_read=False,
               function_bank=digest(function_bank), function_role="known normal FIT",
               function_probe_mask_seed=401726))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("score", "mechanism", "diagnose"))
    parser.add_argument("setting", choices=SETTINGS)
    parser.add_argument("arm", choices=("10", "01"))
    args = parser.parse_args()
    {"score": score, "mechanism": mechanism, "diagnose": diagnose}[args.action](args.setting, args.arm)
