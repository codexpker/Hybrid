"""Independent, single-state inference and shared evaluation from identical frozen inputs."""

import argparse
import numpy as np
import torch
from ..tf_multiscale.model import raw_inputs, statistics, reference
from ..tf_pool.scores import combine, weak
from .model import Detector, local_inputs
from .plan import PARENTS, SEEDS, ARMS


class Endpoint:
    def __init__(self, parent, seed, arm="Z"):
        assert parent in PARENTS and seed in SEEDS and arm in ("Z", *ARMS)
        self.net = Detector(seed, parent, arm)

    @torch.no_grad()
    def __call__(self, x, valid=None):
        assert x.ndim == 3 and x.shape[-1] == 192
        return self.net(x, valid)


def rotate(f, v, ref):
    """Cyclic donor in channel order within an identical pair mask and band coverage."""
    b, c, n = v.shape
    codes = []
    for length in (4, 8, 16, 32):
        bits = ref.mask[..., -length:].long()
        codes.append((bits << torch.arange(length, device=f.device)).sum(-1))
    sig = torch.stack(codes, 2) * 64
    for j in (11, 15, 19, 23, 27):
        sig = sig + f[..., j].long() * (1 << (j // 4 - 2))
    sig = sig + 32 * v.long()
    orig = torch.arange(c, device=f.device)
    same = (sig[:, :, :, None] == sig.transpose(1, 2)[:, None, :, :]) & v[..., None]
    distance = (orig[:, None] - orig[None, :] - 1) % c
    ix = distance[None, :, None, :].masked_fill(~same, c).argmin(-1)
    ix = torch.where(v, ix, orig[None, :, None])
    moved = ix != orig[None, :, None]
    donor = f.gather(1, ix[..., None].expand_as(f))
    corrupt = torch.cat([f[..., :6], donor[..., 6:28], f[..., 28:]], -1)
    return (
        donor,
        corrupt,
        [z.float().sum((1, 2)) for z in (v, moved, (corrupt != f).any(-1))],
    )


def interventions(output, net, h, z, ref, w, b2, f, v):
    donor, corrupt, counts = rotate(f, v, ref)
    for k, a in zip(("valid", "movable", "changed"), counts):
        output["diag." + k] = a
    d = net.head(f, v)
    output["diag.permute"] = (d - net.head(donor, v)).abs()
    output["mismatch"] = h + net.head(corrupt, v)
    output["noW"] = b2 + d
    for k, lo, hi in [("noErrors", 1, 6), ("noContinuous", 6, 9), ("noBands", 12, 28)]:
        part = f.clone()
        part[..., lo:hi] = 0
        output[k] = h + net.head(part, v)


def leave_one(head, f, v):
    # For the controlled 8-channel banks only. No receiver index is passed into inference.
    b, c, n = v.shape
    retain = ~torch.eye(c, dtype=torch.bool, device=v.device)
    mask = (v[:, None] & retain[None, :, :, None]).flatten(0, 1)
    copies = f[:, None].expand(-1, c, -1, -1, -1).flatten(0, 1)
    return head(f, v)[:, None] - head(copies, mask).view(b, c)


class Panel:
    """Share teacher, selected pair, frequency features and n=32 only inside a seed."""

    def __init__(self, seed, arms=("Z",), controlled=False, models=None):
        self.seed = seed
        self.controlled = controlled
        self.nets = (
            {p + "." + a: Detector(seed, p, a) for a in arms for p in PARENTS}
            if models is None
            else models
        )
        self.base = self.nets["Z0.Z"]
        self.keys = []

    def __call__(self, b, alternate=None):
        net = self.base
        tf = net.m.tf
        x, v, s, raw, m = raw_inputs(b, b.isfinite())
        history = (tf.context(x, v, 32)[1], *statistics(x, v, False))
        A, sup, diff, stats, legal = tf.graph(x, v, prepared=history, return_pairs=True)
        ref = reference(raw, v, stats, legal)
        w, w1 = weak(ref)
        direct = (
            ref if alternate is None else reference(raw, v, stats, legal, alternate)
        )
        wa = weak(direct)[0] if alternate is not None else w
        prepared = {n: tf.prepare(x, v, n) for n in (4, 8, 16, 32)}
        repl = {n: net.m.own(raw, v, n) for n in (4, 8, 16)}

        def scale(n, g, r):
            detail = []
            e, mu, _ = tf.scale(
                x,
                v,
                *g,
                n,
                raw,
                m,
                s,
                direct,
                prepared=prepared[n],
                reader=r,
                replacement=repl.get(n),
                details=detail,
            )
            err = torch.stack(
                [s[..., 0] * (x[..., -1] - t[..., -1]) for t in (detail[0][0], mu)], -1
            )
            return e, err.masked_fill(~v[..., -1, None], 0)

        long = scale(32, (A, sup, diff), None)
        output = {"W": w, "W1": w1}
        computed = {}
        for label, current in self.nets.items():
            token = {"B.Z": "A.Z", "D.Z": "C.Z"}.get(label, label)
            if token not in computed:
                reader = current.reader
                graph = tf.graph(x, v, reader=reader, prepared=history)
                if self.controlled:
                    a = graph[0].unflatten(2, (-1, 7))
                    positive = a[:, :, :, 1:].sum((2, 3))
                    output["positive." + label] = positive.mean((1, 2))
                    output["zero." + label] = a[:, :, :, 0].sum(2).mean((1, 2))
                    for j in range(4):
                        output[f"lagBand{j}." + label] = positive[..., j].mean(1)
                rows = [scale(n, graph, reader) for n in (4, 8, 16)] + [long]
                e = torch.stack([t[0] for t in rows], 2)
                z = torch.cat(
                    [
                        tf.classify(e)[0][..., None],
                        torch.stack([t[1] for t in rows], 2),
                    ],
                    -1,
                )
                b2 = combine(z, net.w, tf.bias, True)[0]
                h = b2 + net.gamma * w
                output["joint." + label] = z[..., 2].abs().mean((1, 2))
                if label == "Z0.Z":
                    output["own"] = z[..., 1].abs().mean((1, 2))
                    output["B2"] = b2
                if label in ("A.Z", "C.Z"):
                    computed[token] = (z, b2, h)
            else:
                z, b2, h = computed[token]
                for k in (
                    "joint",
                    "positive",
                    "zero",
                    "lagBand0",
                    "lagBand1",
                    "lagBand2",
                    "lagBand3",
                ):
                    if k + "." + token in output:
                        output[k + "." + label] = output[k + "." + token]
            delta = 0.0
            if current.head is not None:
                f, valid = local_inputs(z, direct, v)
                delta = current.head(f, valid)
                output["off." + label] = h
                if self.controlled and alternate is None:
                    impact = leave_one(current.head, f, valid)
                    for i in range(impact.shape[1]):
                        output[f"drop{i}." + label] = impact[:, i]
                if label == "D.Z" and alternate is None:
                    interventions(output, current, h, z, direct, w, b2, f, valid)
                if label == "B.Z" and alternate is None:
                    output["Dhead_R0"] = h + self.nets["D.Z"].head(f, valid)
                if alternate is not None:
                    old, valid = local_inputs(z, ref, v)
                    output["legacy." + label] = h + current.head(old, valid)
            if alternate is not None:
                output["sync." + label] = b2 + net.gamma * wa + delta
                if current.head is not None:
                    output["sync.off." + label] = b2 + net.gamma * wa
            output[label] = h + delta
        self.keys = list(output)
        return torch.stack(list(output.values()), -1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parent", choices=PARENTS)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("arm", choices=("Z", *ARMS))
    parser.add_argument("path")
    parser.add_argument("out")
    a = parser.parse_args()
    data = np.load(a.path)
    x = torch.as_tensor(data["x"], device="cuda", dtype=torch.float32)
    mask = (
        torch.as_tensor(data["valid"], device="cuda", dtype=torch.bool)
        if "valid" in data
        else x.isfinite()
    )
    model = Endpoint(a.parent, a.seed, a.arm)
    np.save(
        a.out,
        torch.cat([model(y, v) for y, v in zip(x.split(16), mask.split(16))])
        .cpu()
        .numpy(),
    )
