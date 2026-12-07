"""Design-only masked IGAD instantiation; not wired into any training queue.

The complete published model and score are unchanged. This module makes the
proposed gradient graph executable for bounded CPU checks, not detection claims.
IGAD motivation: Sun, Zhou, Li, NeurIPS 2025; see the pinned literature audit.
The fixed SOURCE-FIT cap, complementary masks and mixed-target task are explicit
project adaptations, not an exact author implementation.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import copy

import torch


@dataclass(frozen=True)
class ProjectionContract:
    idem_weight: float = .1
    tight_weight: float = .1
    cap_ratio: float = 1.1
    cap_floor: float = 1e-6


@contextmanager
def deterministic_mapping(*models):
    # eval changes dropout only; it MUST NOT turn off input autograd.
    states = [(module, module.training) for model in models for module in model.modules()]
    try:
        for model in models:
            model.eval()
        yield
    finally:
        for module, state in states:
            module.training = state


def current_copy(model):
    snapshot = copy.deepcopy(model).eval().requires_grad_(False)
    return snapshot


def refresh_copy(snapshot, model):
    snapshot.load_state_dict(model.state_dict())
    snapshot.eval().requires_grad_(False)


def reconstruct(model, x, mask):
    """Same-view hidden-only merge; no extra embedding/score/reconstruction head."""
    one, _ = model.view(x, mask)
    two, _ = model.view(x, ~mask)
    patches = torch.where(mask[..., None], one, two)
    return patches.flatten(-2).transpose(1, 2)


def source_fourier_proposals(x, generator):
    """README-style batch Fourier proposals, NOT certified normal trajectories.

    Never mix sources with different C. Independent coefficient draws do not
    preserve phase coupling, propagation, or the original source relation.
    """
    if len(x) < 2:
        raise ValueError("Frequency std requires a real source microbatch >=2")
    f = torch.fft.fft(x.detach().transpose(1, 2), dim=-1)
    real = f.real.mean(0) + f.real.std(0, correction=1) * torch.randn(
        f.shape, generator=generator, device=x.device, dtype=x.dtype)
    imag = f.imag.mean(0) + f.imag.std(0, correction=1) * torch.randn(
        f.shape, generator=generator, device=x.device, dtype=x.dtype)
    return torch.fft.ifft(torch.complex(real, imag), dim=-1).real.transpose(1, 2)


def projection_terms(model, snapshot, z, mask, source_fit_mse, cfg=ProjectionContract()):
    """R(z)->frozen-current R(R(z)), and R(stopgrad(R(z))).

    source_fit_mse is a nonnegative scalar calibrated ONCE on normal SOURCE
    FIT at the common pre-extension initial network. It is never a target MSE.
    The same mask pair is reused in all compositions. All three mappings have
    dropout disabled while keeping their required gradients.
    """
    if any(p.requires_grad for p in snapshot.parameters()):
        raise ValueError("The current-iterate copy must have frozen parameters")
    reference = torch.as_tensor(source_fit_mse, device=z.device, dtype=z.dtype).detach()
    if reference.numel() != 1 or not torch.isfinite(reference) or reference < 0:
        raise ValueError("A finite nonnegative SOURCE-FIT scalar is required")
    cap = (cfg.cap_ratio * reference).clamp_min(cfg.cap_floor)
    with deterministic_mapping(model, snapshot):
        first = reconstruct(model, z, mask)
        # Frozen weights, LIVE input derivative: never no_grad here.
        second_frozen = reconstruct(snapshot, first, mask)
        idem = (first - second_frozen).abs().mean()
        detached_first = first.detach()
        second_live = reconstruct(model, detached_first, mask)
        negative_distance = -(detached_first - second_live).abs().flatten(1).mean(1)
        tight = (cap * torch.tanh(negative_distance / cap)).mean()
    loss = cfg.idem_weight * idem + cfg.tight_weight * tight
    return dict(loss=loss, idem=idem, tight=tight, cap=cap,
                first=first, second_frozen=second_frozen, second_live=second_live)


def normal_source_objective(model, snapshot, x, mask, generator, source_fit_mse):
    """Normal reconstruction/official patch objective plus the single constraint."""
    base = model(x, mask)
    proposals = source_fourier_proposals(x, generator)
    terms = projection_terms(model, snapshot, proposals, mask, source_fit_mse)
    return dict(loss=base["loss"] + terms["loss"], base=base, constraint=terms)


def mixed_target_objective(model, snapshot, x, mask, source_fit_mse):
    """No target-self MSE, no target patch-positive loss, no normal labels.

    Target observations are inputs to the range constraint, NOT normal targets.
    This is not a contamination guarantee; the snapshot may project anomalies
    into its own stable range. The contract requires the ordinary-U and S tests.
    """
    return projection_terms(model, snapshot, x, mask, source_fit_mse)
