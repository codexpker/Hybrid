"""Memory and shape test only. No fitted endpoint scores or public inputs."""

import torch, time
from .plan import ARMS
from .inference import Panel
from .training import Graph


@torch.no_grad()
def run():
    torch.manual_seed(1)
    base = Panel(2025)
    for c in (8, 51):
        st = time.time()
        x = torch.randn(128 if c == 8 else 2048 // c, c, 192, device="cuda")
        nets = {
            key[:-1] + arm: v for arm in ("Z", *ARMS) for key, v in base.nets.items()
        }
        panel = Panel(2025, controlled=c == 8, models=nets)
        graph = Graph(lambda x: (panel(x),), x)
        direct = graph(x)[0]
        keys = panel.keys
        assert len(keys) == direct.shape[-1]
        if c == 8:
            swap = Graph(lambda a, b: (panel(a, b),), x, x.flip(0))
            y = swap(x, x.flip(0))[0]
            for s in ["W", "own"] + [n for n in keys if n.startswith("joint.")]:
                assert torch.equal(direct[:, keys.index(s)], y[:, panel.keys.index(s)])
            del swap
        for _ in range(5):
            graph(x)
        torch.cuda.synchronize()
        print(c, time.time() - st, torch.cuda.max_memory_allocated(), len(keys))
        del graph


if __name__ == "__main__":
    run()
