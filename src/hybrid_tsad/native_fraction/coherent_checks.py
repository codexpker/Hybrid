"""Run input, alignment, substitution, fallback and target-likelihood witnesses."""

import sys
import torch
from .operating_state import parent, COHERENT_OUT
from .coherent_state import mapping
from .response_state import ResponseState
from .anchored_probe import records
from .coherent_cache import check
from .train import write


def verify(seed, init):
    model, sha = parent("coherent_full", seed, init)
    x, ids = records(680001, 32, 4, 0.04, "propagated")
    rc = ids[:, 4]
    b = torch.arange(len(x), device=x.device)
    xx = x.clone().requires_grad_()
    mu, p, level, alpha, g = model.physical(xx)
    grad = torch.autograd.grad(mu[b, rc].mean(-1).sum(), xx)[0]
    with torch.no_grad():
        changed = x.clone()
        changed[b, 64:, rc] += 100
        mu2, p2, lv2, aa, _ = model.physical(changed)
        error = max(
            float((v[b, rc] - z[b, rc]).abs().max())
            for v, z in [(mu, mu2), (p, p2), (level, lv2), (alpha, aa)]
        )
        assert error == 0 and grad[b, 64:, rc].abs().max() == 0
        shifted = x.clone()
        shifted[b, :64, rc] += 2
        f, d, v, base, order = model.components(x)
        ff = model.components(shifted)[0]
        assert torch.equal(f[0][b, rc], ff[0][b, rc])
        shift = (level[b, rc] - model.physical(shifted)[2][b, rc]).abs().max().item()
        assert shift < 1e-4 and grad[:, 64:].abs().max() > 0
        flat = torch.zeros_like(x)
        flat[:, 64:] = x[:, 64:]
        no = model.physical(flat)
        assert no[3].abs().max() == 0
        # Independently calculate each normal sender from its own loadings but the
        # receiver's state, not from the candidate basis correction in mapping().
        _, _, _, _, _, edges = ResponseState.components(model, x, diagnostics=True)
        for offset in (0.0, 0.045):
            w = torch.full((36,), offset, device=x.device)
            state = (
                f[0]
                + (
                    f[0] @ w[:20].reshape(4, 5)[:, :4].mT + w[:20].reshape(4, 5)[:, 4]
                ).tanh()
            )
            coeff, _, normal, _, _ = mapping(f, w[:20].reshape(4, 5), w[20:])
            total = coeff[..., :1].clone().expand_as(d).clone()
            for l, (ix, cur, k, risk, var, lev, _) in enumerate(edges):
                sender = f[2].gather(1, ix.expand(-1, -1, 5))
                sl = sender[..., 0] + (sender[..., 1:] * state).sum(-1)
                response = k / (1 + risk * (1 + lev)) * (sl - sender[..., 0])[..., None]
                total += coeff[..., l + 1 : l + 2] * response
            substitution = float((total - normal[..., None]).abs().max())
            assert substitution < 1e-5
        p_delta = (model.physical(x, w)[1] - p).abs().max().item()
        assert p_delta > 0
    witness = check(seed, init, "coherent_full")
    write(
        COHERENT_OUT / "witness" / f"{seed}_{init}.json",
        dict(
            parent=sha,
            hidden_error=error,
            own_shift_error=shift,
            normal_substitution_error=substitution,
            peer_dc_gradient=float(grad[:, 64:].abs().max()),
            abstain_weight=float(no[3].abs().max()),
            precision_change=p_delta,
            score_gaussian_student_value_gradient=witness["errors"],
        ),
    )


if __name__ == "__main__":
    verify(int(sys.argv[1]), sys.argv[2])
