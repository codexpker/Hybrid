import numpy as np
import pandas as pd
import torch
from .target_response import OUT, PARAMS, prediction, score, pack, structure, parent
from .normal_evidence import sufficient, score as old_score
from .joint_trajectory import SEEDS, shift4, sender
from .train import batches, normal_groups


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    rows = []
    for seed in SEEDS:
        model, _ = parent("protected", seed, "source")
        for group, x in zip(
            ("TEP", "HAI"),
            batches(
                normal_groups("source")["select"], np.random.default_rng(98543), 12
            ),
        ):
            with torch.no_grad():
                parts = structure(model, x)
                f = pack(parts)
                original = sufficient(model, x)
            z = torch.zeros(PARAMS, device="cuda")
            torch.testing.assert_close(
                score(f, z), old_score(original, z[:3]), atol=0, rtol=0
            )
            y = x[:, 64:].mT
            b, center, ix, g, zrole, p, ld, logs, pi = parts[:9]
            w = torch.linspace(-0.21, 0.19, PARAMS, device="cuda").requires_grad_()
            base, mu = prediction(parts, y, w)
            _, zero_pred = prediction(parts, y, z)
            torch.testing.assert_close(
                zero_pred,
                center + g[..., None] * shift4(sender(y - b, ix)),
                rtol=0,
                atol=0,
            )
            r = y - mu
            q = (r.unsqueeze(-2) @ p @ r.unsqueeze(-1))[..., 0, 0]
            direct = old_score(
                torch.stack(
                    (
                        (q[..., None] * logs.exp()).sum(1),
                        (ld[..., None] + 8 * logs).sum(1),
                        pi,
                        original[..., 3],
                    ),
                    -1,
                ),
                w[:3],
            )
            fast = score(f, w)
            gd = torch.autograd.grad(direct.mean(), w)[0]
            gf = torch.autograd.grad(fast.mean(), w)[0]
            torch.testing.assert_close(fast, direct, rtol=4e-5, atol=6e-6)
            torch.testing.assert_close(gf, gd, rtol=3e-4, atol=6e-6)
            with torch.no_grad():
                perturbed = y.clone()
                perturbed[torch.arange(len(y), device=y.device), ix[:, 0], 2] += 1
                _, transmitted = prediction(parts, perturbed, w)
                effect = transmitted[:, 0] - mu[:, 0]
                expected = torch.zeros_like(effect)
                expected[:, 6] = g[:, 0] * (1 + w[-1].tanh())
                torch.testing.assert_close(effect, expected, rtol=2e-5, atol=4e-6)
                changed = x.clone()
                changed[:, 64:, 0] += 3
                new = structure(model, changed)
                _, newmu = prediction(new, changed[:, 64:].mT, w)
                torch.testing.assert_close(newmu[:, 0], mu[:, 0], atol=0, rtol=0)
                for i in range(9):
                    torch.testing.assert_close(parts[i], new[i], atol=0, rtol=0)
                changed = x.clone()
                changed[:, :64, 0] += 1
                other = structure(model, changed)
                shifted, _ = prediction(other, changed[:, 64:].mT, w)
                torch.testing.assert_close(
                    shifted[:, 0], base[:, 0], atol=8e-5, rtol=1e-5
                )
            rows.append(
                dict(
                    seed=seed,
                    group=group,
                    score_error=float((direct - fast).abs().max().detach()),
                    grad_error=float((gd - gf).abs().max()),
                    reference_shift=float(
                        (shifted[:, 0] - base[:, 0]).abs().max().detach()
                    ),
                    receiver_update_sd=float(
                        (mu - zero_pred).mean(-1).std(1).mean().detach()
                    ),
                    zero_score_error=0,
                    hidden_receiver_error=0,
                    impulse_error=float((effect - expected).abs().max().detach()),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "checks.csv", index=False)


if __name__ == "__main__":
    main()
