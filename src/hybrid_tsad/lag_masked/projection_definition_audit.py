"""Read-only audit of the registered masked reconstruction composition."""

import argparse
import csv
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch


MICRO = 4
PANEL_COUNT = 128
DROPOUT_SEEDS = tuple(range(821000, 821008))
GRADIENT_SEEDS = DROPOUT_SEEDS[:4]
ROOT = Path("results/lag_masked_projection_v1")
OLD = Path("results/lag_masked_v1/models/2025")
CHECKPOINTS = {
    "warm": (OLD / "base/warm/selected.pt", "29c4e4fe0d23419b308f3ac84ba1ff539570b3953efbbe695968f93e5fcbf199"),
    "M0": (OLD / "base/source/selected.pt", "ecebecb1bdd9944d23a5aaa2209cc6f570718032039a6d356ce803da16e35ebe"),
    "R0": (OLD / "full/source/selected.pt", "8759a9d62191be7e87aee22aff71adf64a312a677303a38ab8ec2e56e55eb787"),
    "M1": (ROOT / "M1/models/2025/base/source/final.pt", "263b953afd484ded19c4ca733af01e19ce75cd450c6403599384b9696da28880"),
    "R1": (ROOT / "R1/models/2025/full/source/final.pt", "6f6e916cc34cf7988cb90a55bacb1a0f09c93027167ea7fd9390bcddc7654285"),
}


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def analytic():
    rho = 0.8
    covariance = np.array([[1, rho], [rho, 1]])
    operator = np.array([[0, rho], [rho, 0]])
    identity = np.eye(2)
    residual = operator - identity
    composition_residual = operator @ operator - operator
    mse = np.diag(residual @ covariance @ residual.T)
    composition_mse = np.trace(composition_residual @ covariance @ composition_residual.T)
    completion = np.array([[0, rho], [0, 1]])
    np.testing.assert_allclose(mse, 1 - rho**2)
    np.testing.assert_allclose(composition_mse, 2 * rho**2 * (1 - rho**2))
    np.testing.assert_array_equal(completion @ completion, completion)
    return {
        "rho": rho, "covariance": covariance.tolist(), "f_matrix": operator.tolist(),
        "f_squared_matrix": (operator @ operator).tolist(),
        "optimal_mse_per_coordinate": mse.tolist(),
        "composition_squared_distance_expectation": float(composition_mse),
        "completion_hiding_coordinate_1": completion.tolist(),
        "completion_idempotent": True,
    }


def save_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_source_assets():
    from .data import Source

    source = Source()
    calibration = json.loads((ROOT / "calibration.json").read_text())
    return source, float(calibration["a0"])


@contextmanager
def restore_modes_and_rng(model, device):
    training_modes = [(module, module.training) for module in model.modules()]
    cuda_devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        try:
            yield
        finally:
            for module, training in training_modes:
                module.training = training


def seed_dropout(seed, device):
    torch.random.default_generator.manual_seed(seed)
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.manual_seed(seed)


def fixed_batches(source, device):
    from .model import mask_pair

    rows = []
    for role in ("fit", "select"):
        for domain, name in enumerate(("TEP", "HAI")):
            panel = source.panel(role, domain, PANEL_COUNT)
            for offset in range(0, len(panel), MICRO):
                members = panel[offset:offset + MICRO]
                x = torch.as_tensor(
                    source.windows(domain, [r for r, _ in members], [t for _, t in members], role),
                    device=device,
                )
                mask_seed = 770000 + domain * 10000 + offset
                generator = torch.Generator().manual_seed(mask_seed)
                mask = mask_pair(len(x), x.shape[-1], generator).to(device)
                rows.append((dict(role=role, source=name, batch_offset=offset,
                                  windows=len(x), variables=x.shape[-1], mask_seed=mask_seed,
                                  panel_indices=json.dumps(members),
                                  input_sha256=sha256(x.cpu().numpy().tobytes()).hexdigest(),
                                  mask_sha256=sha256(mask.cpu().numpy().tobytes()).hexdigest()), x, mask))
    return rows


def losses(output):
    return {"L0": output["loss"].item(), "mse": output["mse"].item(),
            "patch_contrast": output["contrast"].item()}


def reconstruction(output):
    return output["reconstruction"].flatten(-2).transpose(1, 2)


def range_values(terms):
    first = terms["first"]
    delta = first - terms["second_frozen"]
    distance = delta.abs().flatten(1).mean(1)
    return dict(I=terms["idem"].item(), T=terms["tight"].item(), J=terms["loss"].item(),
                cap=terms["cap"].item(), cycle_l1=distance.mean().item(),
                cycle_mse=delta.square().mean().item(),
                cycle_l1_over_cap=distance.mean().item() / terms["cap"].item(),
                distance_over_3cap_fraction=(distance > 3 * terms["cap"]).float().mean().item(),
                cycle_on_paths_max_abs=(terms["second_frozen"] - terms["second_live"]).abs().max().item())


@torch.no_grad()
def paired_risk(model, snapshot, x, mask, a0, device, batch_seed):
    from .projection_contract import projection_terms

    with restore_modes_and_rng(model, device):
        model.eval()
        base = model(x, mask)
        terms = projection_terms(model, snapshot, x, mask, a0)
        eval_recon = reconstruction(base)
        difference = (eval_recon - terms["first"]).abs().max().item()
        assert difference == 0.0, difference
        cycles = range_values(terms)
        model.train()
        train_rows, outputs = [], []
        for seed in DROPOUT_SEEDS:
            seed_dropout(seed + batch_seed * len(DROPOUT_SEEDS), device)
            train = model(x, mask)
            train_rows.append(dict(dropout_seed=seed + batch_seed * len(DROPOUT_SEEDS), **losses(train)))
            outputs.append(reconstruction(train).double())
        stack = torch.stack(outputs)
        mean = stack.mean(dim=0)
        variance = stack.var(dim=0, correction=0)
        recon_metrics = dict(
            eval_reconstruction_mean=eval_recon.double().mean().item(),
            train_reconstruction_mean=mean.mean().item(),
            train_mean_vs_eval_mse=(mean - eval_recon).square().mean().item(),
            train_pointwise_variance=variance.mean().item(),
            mean_train_prediction_mse=(mean - x).square().mean().item(),
        )
        return dict(**{"eval_" + k: v for k, v in losses(base).items()},
                    eval_forward_vs_reconstruct_max_abs=difference, **cycles, **recon_metrics), train_rows


def summarize_risk(batches, repeats):
    panels = {}
    for batch in batches:
        key = tuple(batch[k] for k in ("checkpoint", "role", "source"))
        panels.setdefault(key, []).append(batch)
    samples = {}
    for row in repeats:
        key = tuple(row[k] for k in ("checkpoint", "role", "source")) + (row["repeat"],)
        samples.setdefault(key, []).append(row)

    def average(rows, key):
        return float(np.average([row[key] for row in rows], weights=[row["windows"] for row in rows]))

    result = []
    for (checkpoint, role, source), rows in panels.items():
        panel = dict(checkpoint=checkpoint, role=role, source=source,
                     windows=sum(r["windows"] for r in rows),
                     eval_reconstruction_max_difference=max(r["eval_forward_vs_reconstruct_max_abs"] for r in rows))
        for field in ("eval_L0", "eval_mse", "eval_patch_contrast", "I", "T", "J", "cycle_l1", "cycle_mse",
                      "cycle_l1_over_cap", "distance_over_3cap_fraction", "eval_reconstruction_mean",
                      "train_reconstruction_mean", "train_mean_vs_eval_mse",
                      "mean_train_prediction_mse", "train_pointwise_variance"):
            panel[field] = average(rows, field)
        for metric in ("L0", "mse", "patch_contrast"):
            estimates = [average(samples[(checkpoint, role, source, i)], metric) for i in range(len(DROPOUT_SEEDS))]
            panel[f"train_{metric}_mean"] = float(np.mean(estimates))
            panel[f"train_{metric}_sd"] = float(np.std(estimates, ddof=1))
            panel[f"train_minus_eval_{metric}"] = panel[f"train_{metric}_mean"] - panel[f"eval_{metric}"]
        result.append(panel)
    return result


def panel_gradients(model, snapshot, x, mask, a0, device, meta):
    from .projection_contract import projection_terms, source_fourier_proposals

    named_parameters = list(model.named_parameters())
    parameters = [parameter for _, parameter in named_parameters]

    def grad(loss, retain=False):
        values = torch.autograd.grad(loss, parameters, retain_graph=retain, allow_unused=True)
        return tuple(torch.zeros_like(p) if v is None else v.detach() for v, p in zip(values, parameters))

    with restore_modes_and_rng(model, device):
        model.eval()
        base = {"L0_eval": grad(model(x, mask)["loss"])}
        model.train()
        for seed in GRADIENT_SEEDS:
            seed_dropout(seed, device)
            base[f"L0_train_{seed}"] = grad(model(x, mask)["loss"])
        base["L0_train_mean"] = tuple(
            torch.stack([base[f"L0_train_{seed}"][i] for seed in GRADIENT_SEEDS]).mean(0)
            for i in range(len(parameters))
        )
        generator = torch.Generator(device=device).manual_seed(822001)
        proposals = source_fourier_proposals(x, generator)
        norm_rows, direction_rows, graph_rows = [], [], []
        for scope, proposal in (("same_normal_X", x), ("formal_source_Fourier_X", proposals)):
            terms = projection_terms(model, snapshot, proposal, mask, a0)
            first = terms["first"]
            jacobian_vector = torch.autograd.grad(terms["second_frozen"].sum(), first, retain_graph=True)[0]
            detached_route = torch.autograd.grad(
                terms["tight"], first, retain_graph=True, allow_unused=True
            )[0]
            assert detached_route is None
            assert all(not p.requires_grad and p.grad is None for p in snapshot.parameters())
            vectors = dict(base, I=grad(terms["idem"], True),
                           T=grad(terms["tight"], True), J=grad(terms["loss"]))
            graph_rows.append(dict(**meta, constraint_input=scope, **range_values(terms),
                                   frozen_input_Jt_ones_norm=jacobian_vector.norm().item(),
                                   tight_first_disconnected=True, snapshot_parameters_frozen=True))
            groups = sorted({name.split(".")[0] for name, _ in named_parameters})
            for group in groups + ["all"]:
                ids = [i for i, (name, _) in enumerate(named_parameters)
                       if group == "all" or name.split(".")[0] == group]
                flat = {key: torch.cat([values[i].flatten() for i in ids]).double()
                        for key, values in vectors.items()}
                torch.testing.assert_close(flat["J"], 0.1 * (flat["I"] + flat["T"]), rtol=2e-4, atol=1e-7)
                sizes = {key: vec.norm().item() for key, vec in flat.items()}
                for key, size in sizes.items():
                    norm_rows.append(dict(**meta, constraint_input=scope, parameter_group=group, term=key, grad_norm=size))
                pairs = [("L0_eval", "L0_train_mean"), ("I", "T")]
                pairs += [(term, c) for term in ("L0_eval", "L0_train_mean") for c in ("I", "T", "J")]
                pairs += [("L0_eval", f"L0_train_{seed}") for seed in GRADIENT_SEEDS]
                for left, right in pairs:
                    denominator = sizes[left] * sizes[right]
                    cosine = torch.dot(flat[left], flat[right]).item() / denominator if denominator > 0 else None
                    direction_rows.append(dict(**meta, constraint_input=scope, parameter_group=group,
                                               left=left, right=right, cosine=cosine))
        return norm_rows, direction_rows, graph_rows


def peak_availability(path):
    folder = path.parent
    curve = json.loads((folder / "curve.json").read_text())
    peak = max(curve, key=lambda row: row["select"])
    # The original queue writes rolling latest, initial, selected, and final.
    archives = []
    for file in sorted(folder.glob("*.pt")):
        checkpoint = torch.load(file, map_location="cpu", weights_only=True)
        archives.append(dict(file=file.name, step=checkpoint["step"]))
    return dict(peak=peak, available=archives,
                peak_checkpoint_available=any(r["step"] == peak["step"] for r in archives))


@torch.no_grad()
def dropout_switch(model, x, mask, device):
    """Test whether the explicit Dropout modules account for the mode gap."""
    dropouts = [module for module in model.modules() if isinstance(module, torch.nn.Dropout)]
    with restore_modes_and_rng(model, device):
        model.eval()
        eval_output = model(x, mask)
        for module in dropouts:
            module.train()
        seed_dropout(DROPOUT_SEEDS[0], device)
        eval_with_dropout = model(x, mask)

        model.train()
        seed_dropout(DROPOUT_SEEDS[0], device)
        train_output = model(x, mask)
        for module in dropouts:
            module.eval()
        train_without_dropout = model(x, mask)

        return dict(
            dropout_modules=len(dropouts),
            train_vs_eval_enabled_reconstruction_max_abs=(
                reconstruction(train_output) - reconstruction(eval_with_dropout)).abs().max().item(),
            eval_vs_train_disabled_reconstruction_max_abs=(
                reconstruction(eval_output) - reconstruction(train_without_dropout)).abs().max().item(),
            train_vs_eval_enabled_L0_abs=abs(losses(train_output)["L0"] - losses(eval_with_dropout)["L0"]),
            eval_vs_train_disabled_L0_abs=abs(losses(eval_output)["L0"] - losses(train_without_dropout)["L0"]),
        )


def run_dropout_switch(output, device):
    from .model import MaskedDetector

    started = time.perf_counter()
    torch.set_num_threads(1)
    source, _ = load_source_assets()
    fixed = [(meta, x, mask) for meta, x, mask in fixed_batches(source, device) if meta["batch_offset"] == 0]
    rows = []
    for name, (path, sha) in CHECKPOINTS.items():
        assert digest(path) == sha
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = MaskedDetector(checkpoint["arm"]).to(device)
        model.load_state_dict(checkpoint["model"])
        for meta, x, mask in fixed:
            rows.append(dict(checkpoint=name, **meta, **dropout_switch(model, x, mask, device)))
    save_csv(output / "dropout_switch.csv", rows)
    save_json(output / "dropout_switch_run.json", dict(
        elapsed_seconds=time.perf_counter() - started, source_sha256=digest(__file__),
        device=str(device), checkpoints=len(CHECKPOINTS), probes=len(rows), optimizer_steps=0))


def run(output, device):
    from . import model as model_module
    from . import projection_contract as contract

    torch.set_num_threads(1)
    started = time.perf_counter()
    source, a0 = load_source_assets()
    fixed = fixed_batches(source, device)
    risk_rows, repeat_rows, norms, directions, graph = [], [], [], [], []
    identities, peaks = {}, {}
    for name, (path, sha) in CHECKPOINTS.items():
        assert digest(path) == sha, path
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = model_module.MaskedDetector(checkpoint["arm"]).to(device)
        model.load_state_dict(checkpoint["model"])
        snapshot = contract.current_copy(model)
        identities[name] = dict(artifact=str(path), sha256=sha, step=checkpoint["step"], arm=checkpoint["arm"],
                                archived_adam_present=bool(checkpoint["optimizer"]["state"]))
        if name in ("M1", "R1"):
            peaks[name] = peak_availability(path)
        original_modes = [module.training for module in model.modules()]
        original_cpu_rng = torch.get_rng_state()
        original_cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
        for meta, x, mask in fixed:
            metadata = dict(checkpoint=name, **meta)
            risk, repeats = paired_risk(model, snapshot, x, mask, a0, device, meta["batch_offset"])
            risk_rows.append(dict(**metadata, **risk))
            repeat_rows.extend(dict(**metadata, repeat=i, **row) for i, row in enumerate(repeats))
            if meta["role"] == "fit" and meta["batch_offset"] == 0:
                n, d, g = panel_gradients(model, snapshot, x, mask, a0, device, metadata)
                norms.extend(n)
                directions.extend(d)
                graph.extend(g)
        assert [module.training for module in model.modules()] == original_modes
        assert torch.equal(original_cpu_rng, torch.get_rng_state())
        if original_cuda_rng is not None:
            assert torch.equal(original_cuda_rng, torch.cuda.get_rng_state(device))
        for key, value in model.state_dict().items():
            assert torch.equal(value.cpu(), checkpoint["model"][key]), (name, key)
        assert digest(path) == sha
        print(f"Verified {name} at step {checkpoint['step']}", flush=True)
    save_csv(output / "batch_risk.csv", risk_rows)
    save_csv(output / "dropout_repeats.csv", repeat_rows)
    save_csv(output / "panel_risk.csv", summarize_risk(risk_rows, repeat_rows))
    save_csv(output / "gradient_norms.csv", norms)
    save_csv(output / "gradient_directions.csv", directions)
    save_csv(output / "gradient_graph.csv", graph)
    save_json(output / "run.json", dict(
        device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        torch_version=torch.__version__, cuda_build=torch.version.cuda, dtype="float32",
        cuda_matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        microbatch=MICRO, panel_count=PANEL_COUNT, dropout_seed_bases=DROPOUT_SEEDS,
        gradient_dropout_seeds=GRADIENT_SEEDS, a0=a0, checkpoint_identities=identities, peaks=peaks,
        sources=["TEP normal", "HAI normal"], split=["fit", "select"],
        source_files_sha256={Path(file).name: digest(file) for file in
                             (__file__, model_module.__file__, contract.__file__)},
        final_checkpoints_byte_unchanged=True, rng_and_modes_restored=True,
        optimizer_steps=0, target_access=False,
        elapsed_seconds=time.perf_counter() - started))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--analytic-only", action="store_true")
    modes.add_argument("--dropout-switch-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    save_json(args.output / "analytic.json", analytic())
    if args.dropout_switch_only:
        run_dropout_switch(args.output, torch.device(args.device))
    elif not args.analytic_only:
        run(args.output, torch.device(args.device))


if __name__ == "__main__":
    main()
