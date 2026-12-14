"""Targeted architecture and scoring tests on discarded copies."""

import json
from pathlib import Path

import torch

from .data import write
from .guided_model import Guided, GuidedRead
from .guided_score import context, extract_fixed
from .guided_train import OUT
from .interval_relation import sample, setup, source
from .model import evaluation_masks


def main():
    setup(2025)
    x = torch.tensor(sample("select", 0)[0][:12], device="cuda", dtype=torch.float32)
    masks = evaluation_masks(8, "cuda")
    mask = masks[0].expand(len(x), -1, -1)
    frozen = source(Path("results"), 2025)
    s = frozen(x, mask)["score"].detach()
    frozen.read.__class__ = GuidedRead
    torch.testing.assert_close(frozen(x, mask)["score"], s)
    res = {}
    for arm in ["B1", "B2"]:
        net = Guided(arm).cuda().eval()
        net.load_state_dict(frozen.state_dict(), strict=False)
        a, t = net.view(x, mask, True)
        hidden = mask.repeat_interleave(16, -1)
        b, u = net.view(x + hidden.mT * 200, mask, True)
        for v, w in [
            (a, b),
            (t["attention"], u["attention"]),
            (t["alpha"], u["alpha"]),
        ]:
            torch.testing.assert_close(v, w, atol=0, rtol=0)
        loss = net(x, mask)["loss"]
        loss.backward()
        for p in net.read.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()
        assert net.read.guide.grad.norm() > 0
        if arm == "B2":
            assert net.read.mix.grad.abs() > 0
        res[arm] = dict(
            guide=net.read.guide.grad.tolist(),
            mix=float(net.read.mix.grad) if arm == "B2" else None,
        )
        with torch.no_grad():
            inp = extract_fixed(x, net, masks)[0]
            torch.testing.assert_close(inp[-1].mean(-1), net.score(x))
            y = x.clone()
            y[:, -32:] += 100
            torch.testing.assert_close(
                inp[1], context(y.mT, masks.repeat_interleave(16, -1)), rtol=0, atol=0
            )
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                z = extract_fixed(x, net, masks)[0]
            graph.replay()
            for v, w in zip(inp, z):
                torch.testing.assert_close(v, w)
    print(json.dumps(res))
    write(OUT / "checks.json", res)


if __name__ == "__main__":
    main()
