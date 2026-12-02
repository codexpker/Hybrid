"""Evaluate immutable disagreement. Orders, complementary masks and attention stay per window."""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch_frft.frft_module import frft, ifrft

from .local_evidence_source import OUT, network
from .local_evidence_target import roles
from .native_v_conditioning import actual_mask_bits
from .timeradar_history_smd import array_hash
from .trajectory_experiment import dump


def together(net, seq, mask, disable_order=False):
    # Only expensive convolutions, decoder and attention are stacked. Native
    # FRFT/I-FRFT still get the true scalar order for each separate window.
    B, _, C = seq.shape
    mem = []
    own = []
    for h in seq[:, :-100].split(1):
        m, o = net.history(h)
        mem.append(m.flatten(0, 1))
        own.append(o)
    own = torch.stack(own)
    mem = torch.stack(mem)
    x = seq[:, -100:].transpose(1, 2)
    alpha = []
    rotated = []
    for i, current in enumerate(x):
        a0 = net.native.net(current.mean(0)).squeeze()
        offset = net.order_offset(own[i].mean(0)).tanh().squeeze()
        a = (torch.logit(a0, eps=1e-6) + (0.0 if disable_order else offset)).sigmoid()
        alpha.append(a)
        rotated.append(frft(current.to(torch.complex64), a, dim=-1))
    z = torch.stack(rotated)

    def project(value, module):
        v = module(value.unfold(-1, 5, 5))
        return (
            v[:, None]
            .expand(-1, 10, -1, -1, -1)
            .masked_fill(mask[None, ..., None], 0)
            .flatten(0, 2)
        )

    real = project(z.real, net.native.real_input_embed)
    imag = project(z.imag, net.native.imag_input_embed)
    orders = torch.stack(alpha)[:, None].expand(-1, 10 * C).reshape(-1)
    rep = net.native.encoder(real, imag, orders)
    ri = torch.cat((rep.real, rep.imag), -1)
    query = net.query(ri).reshape(B, 10, C, 20, -1) + own[:, None, :, None]
    read = net.cross(query.flatten(1, 3), mem, mem, need_weights=False)[0]
    a, b = net.output(read).reshape(B * 10 * C, 20, 512).chunk(2, -1)
    dec = net.native.decoder(rep + torch.complex(a, b)).reshape(B, 10 * C, 100)
    return torch.stack(
        [
            ifrft(dec[i], alpha[i], dim=-1)
            .abs()
            .reshape(10, C, 100)[:, :, -1]
            .var(0, correction=1)
            .mean()
            for i in range(B)
        ]
    )


@torch.no_grad()
def measure(w, d, state, part, parts, *, pilot=False):
    tic = time.monotonic()
    net, parent = network(w, "initial" if state == "initial" else "full")
    x, origin, pub, query, _, f = roles(w, d)
    if state == "initial":
        if f is None:
            raise ValueError("No F support")
        keys = np.union1d(
            np.arange(*query),
            np.unique(np.hstack([f[k].ravel() for k in ("copy", "positive", "negative")])),
        )
    else:
        keys = np.arange(*pub)
    if pilot:
        keys = keys[np.linspace(0, len(keys) - 1, 64, dtype=int)]
    ix = keys[len(keys) * part // parts : len(keys) * (part + 1) // parts]
    dev = torch.tensor(x, device="cuda")
    mask = (
        actual_mask_bits(x.shape[-1], "cuda").to("cuda")
        if torch.is_tensor(actual_mask_bits(x.shape[-1], "cuda"))
        else torch.as_tensor(actual_mask_bits(x.shape[-1], "cuda"), device="cuda")
    )
    offs = torch.arange(-611, 1, device="cuda")
    vals = []
    if state == "no_order":
        net.order_offset.weight.zero_()
        net.order_offset.bias.zero_()
    worst = 0.0
    serial = False
    recomputed = 0
    for i in range(0, len(ix), 4):
        seq = dev[torch.tensor(ix[i : i + 4] - origin, device="cuda")[:, None] + offs]

        def direct():
            return torch.stack(
                [
                    net(v[:, :-100], v[:, -100:], history_start=0, current_start=512)[1][0]
                    for v in seq.split(1)
                ]
            )

        values = direct() if serial else together(net, seq, mask, state == "no_order")
        if pilot or i in (0, len(ix) // 8 * 4, (len(ix) - 1) // 4 * 4):
            expected = direct()
            worst = max(worst, float((expected - values).abs().max()))
            if not torch.allclose(expected, values, rtol=3e-4, atol=3e-6):
                if i:
                    # Discard every batched value already produced for this shard.
                    vals = []
                    recomputed = i
                    for start in range(0, i, 4):
                        prior = dev[
                            torch.tensor(ix[start : start + 4] - origin, device="cuda")[:, None]
                            + offs
                        ]
                        vals.append(
                            torch.stack(
                                [
                                    net(
                                        v[:, :-100], v[:, -100:], history_start=0, current_start=512
                                    )[1][0]
                                    for v in prior.split(1)
                                ]
                            )
                            .cpu()
                            .numpy()
                        )
                serial = True
                values = expected
        vals.append(values.cpu().numpy())
    dest = w / OUT / ("pilot" if pilot else "variance") / d / state
    dest.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(dest / f"{part}.npz", index=ix, V=np.concatenate(vals))
    elapsed = time.monotonic() - tic
    dump(
        dest / f"{part}.json",
        dict(
            parent=parent,
            mode=state,
            parts=parts,
            part=part,
            input_hash=array_hash(x),
            points=len(ix),
            seconds=elapsed,
            windows_per_sec=len(ix) / elapsed,
            serial=serial,
            recomputed_points=recomputed,
            max_B1_error=worst,
            peak_bytes=torch.cuda.max_memory_allocated(),
        ),
    )
    print(d, state, part, len(ix), elapsed, serial, worst, flush=True)


def join(w, d, state):
    dest = w / OUT / "variance" / d / state
    import json

    receipts = [json.loads(p.read_text()) for p in dest.glob("*.json")]
    receipts.sort(key=lambda x: x["part"])
    assert receipts and len(receipts) == receipts[0]["parts"]
    ix = []
    v = []
    for i, r in enumerate(receipts):
        assert (r["part"], r["parent"], r["input_hash"]) == (
            i,
            receipts[0]["parent"],
            receipts[0]["input_hash"],
        )
        with np.load(dest / f"{i}.npz") as a:
            ix.append(a["index"])
            v.append(a["V"])
    keys = np.concatenate(ix)
    assert (np.diff(keys) > 0).all()
    np.savez_compressed(
        dest.with_suffix(".npz"),
        index=keys,
        V=np.concatenate(v),
        parent=r["parent"],
        input_hash=r["input_hash"],
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    w = Path(sys.argv[1]).resolve()
    if sys.argv[2] == "join":
        join(w, *sys.argv[3:5])
    else:
        measure(w, *sys.argv[2:4], int(sys.argv[4]), int(sys.argv[5]), pilot="--pilot" in sys.argv)
