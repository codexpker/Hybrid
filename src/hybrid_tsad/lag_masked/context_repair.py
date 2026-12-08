"""View-local context correction around the unchanged full masked backbone."""

import torch
from torch.nn import functional as F

from .model import N, P, evaluation_masks
from .vendor.contrast import contrastive_loss


def priorities(mask, seed, shared=False):
    """Independent mask RNG. At deployment, every window gets the same plan."""
    generator = torch.Generator(device=mask.device).manual_seed(seed)
    shape = (2, 1, mask.shape[1], N) if shared else (2, *mask.shape)
    return torch.rand(shape, device=mask.device, generator=generator).expand(2, *mask.shape)


def inner_masks(hidden, order):
    # The three lowest priorities among the six visible patches go to part 1.
    first = torch.zeros_like(hidden)
    indices = order.masked_fill(hidden, torch.inf).argsort(dim=-1)[..., :3]
    first.scatter_(-1, indices, True)
    second = ~hidden & ~first
    return hidden | first, hidden | second, first


def patches(x):
    return x.transpose(1, 2).unflatten(-1, (N, P))


def window(x):
    return x.flatten(-2).transpose(1, 2)


def view_prediction(model, x, hidden, order, tau_in, *, repair, inner, inspect=False):
    if model.training:
        raise ValueError("Context repair uses eval numerical mode with caller-controlled autograd")
    actual = patches(x)
    metrics = {}
    if repair or inner or inspect:
        h1, h2, first = inner_masks(hidden, order)
        # Each call hides H and its supervised partition. H never contributes
        # to either input or to q[V], even if the two calls are run together.
        with torch.set_grad_enabled(torch.is_grad_enabled() and inner):
            q1, _ = model.view(x, h1)
            q2, _ = model.view(x, h2)
            q = torch.where(first[..., None], q1, q2).masked_fill(hidden[..., None], 0)
        visible_error = (actual - q).masked_fill(hidden[..., None], 0)
        if inner:
            metrics["inner_sse"] = visible_error.square().sum()
        if repair:
            adjustment = (visible_error - visible_error.clamp(-tau_in, tau_in)).detach()
        else:
            adjustment = torch.zeros_like(visible_error)
        repaired = actual.masked_fill(hidden[..., None], 0) - adjustment
        if inspect:
            metrics.update(q=q, adjustment=adjustment, visible_input=repaired, inner_error=visible_error)
        pred, details = model.view(window(repaired) if repair else x, hidden)
    else:
        pred, details = model.view(x, hidden)
    if inspect:
        metrics.update(details)
    return pred, metrics


def quadratic_huber(residual, tau):
    magnitude = residual.abs()
    return torch.where(magnitude <= tau, residual.square(), 2 * tau * magnitude - tau**2)


def forward(model, x, mask, order, tau_in, *, repair=False, inner=False, loss=True,
            tau_out=None, inspect=False):
    first, m1 = view_prediction(model, x, mask, order[0], tau_in, repair=repair, inner=inner, inspect=inspect)
    second, m2 = view_prediction(model, x, ~mask, order[1], tau_in, repair=repair, inner=inner, inspect=inspect)
    prediction = torch.where(mask[..., None], first, second)
    actual = patches(x)
    original_embed = model.encoder.patch_embedding(actual)
    predicted_embed = model.encoder.patch_embedding(prediction)
    residual = actual - prediction
    result = {"reconstruction": prediction}
    if loss:
        mse = residual.square().mean()
        patch = contrastive_loss(predicted_embed, original_embed, x.shape[0], x.shape[2])
        result.update(mse=mse, patch=patch, outer_l0=mse + .005 * patch)
        reconstruction_risk = mse if tau_out is None else quadratic_huber(residual, tau_out).mean()
        result["loss"] = reconstruction_risk + .005 * patch
    if inner:
        # The two visible subsets across the outer pair cover every coordinate
        # once. Within each view, q[V] came from exactly one held-out call.
        result["inner"] = (m1["inner_sse"] + m2["inner_sse"]) / actual.numel()
    if not loss or inspect:
        cosine = F.cosine_similarity(original_embed, predicted_embed, dim=-1, eps=1e-8)
        local = residual.abs() + (1 - cosine)[..., None]
        result.update(score=local[:, :, -1, -1].mean(1), local=local)
    if inspect:
        result["views"] = (m1, m2)
    return result


def score(model, x, tau_in, repair, inspect=False):
    scores = []
    for i, mask in enumerate(evaluation_masks(x.shape[-1], x.device)):
        mask = mask[None].expand(len(x), -1, -1)
        order = priorities(mask, 821611 + i, shared=True)
        scores.append(forward(model, x, mask, order, tau_in, repair=repair, loss=False, inspect=inspect))
    system = torch.stack([row["score"] for row in scores]).mean(0)
    if inspect:
        local = torch.stack([row["local"][:, :, -1, -1] for row in scores]).mean(0)
        return system, local, scores
    return system
