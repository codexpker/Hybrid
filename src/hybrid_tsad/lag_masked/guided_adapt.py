"""Graph replay of the identical eval-mode microbatch. Keep masked RNG in engine."""

import sys

import torch

from . import engine as E

ordinary = E.fit_batch


class Objective(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x, mask):
        return self.net(x, mask)["loss"]


def fast(m, x, coefficient, micro=4, *, eval_training=False):
    from .projection_rng import preserve_normal_dropout_rng

    assert eval_training and not m.training and len(x) % micro == 0
    cache = m.__dict__.setdefault("_replays", {})
    width = x.shape[-1]
    if width not in cache:
        dummy = torch.zeros_like(x[:micro])
        flags = torch.zeros((micro, width, 12), dtype=torch.bool, device=x.device)
        flags[:, :, ::2] = True
        with torch.random.fork_rng(devices=[0]):
            cache[width] = torch.cuda.make_graphed_callables(
                Objective(m).eval(),
                (dummy, flags),
                allow_unused_input=True,
                num_warmup_iters=2,
            )
    # Never alias a replay buffer as an optimizer gradient on the first microbatch.
    for par in m.parameters():
        if par.grad is None:
            par.grad = torch.zeros_like(par)
    total = 0.0
    for j in range(0, len(x), micro):
        batch = x[j : j + micro]
        mask = E.mask_pair(len(batch), width, device=batch.device)
        loss = cache[width](batch, mask)
        (coefficient * micro / len(x) * loss).backward()
        total = total + loss.detach() * (micro / len(x))
        if j + micro < len(x):
            preserve_normal_dropout_rng(m, batch, mask)
    return float(total)


def verify(arm):
    from .guided_model import Guided

    E.configure(2025)
    m = Guided(arm).cuda().eval()
    for c in [25, 31, 38, 52, 79]:
        x = (
            torch.randn((8, c * 2, 192), device="cuda")
            .transpose(1, 2)[:, :, :c]
            .contiguous()
        )

        def run(fn):
            torch.manual_seed(331)
            m.zero_grad(set_to_none=True)
            value = fn(m, x, 0.5, 4, eval_training=True)
            grad = torch.cat([p.grad.flatten() for p in m.parameters()])
            return value, grad, torch.cuda.get_rng_state()

        a, g, r = run(ordinary)
        for _ in range(2):
            b, h, s = run(fast)
            print(
                arm, c, a, b, float((g - h).abs().max()), torch.equal(r, s), flush=True
            )
            assert abs(a - b) < 1e-5 and torch.equal(r, s)
            torch.testing.assert_close(g, h, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    if sys.argv[1] != "verify":
        raise ValueError(
            "Graph replay is restricted to the microbatch equivalence check"
        )
    verify(sys.argv[2])
