"""Final patch only. Same visible prefix, encoder, guidance, decoder and score as Joint."""

import sys
import time
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .model import evaluation_masks, restore_read_range
from .innovation_model import Joint

OLD = Path("results/lag_masked_innovation_v1")

ROOT = Path("results/lag_masked_swap_v1")
Z = OLD / "real/D/source/selected.pt"


def checkpoint(tag):
    if tag == "Z":
        return Z
    if tag.startswith("Base"):
        return OLD / "real/D" / ("S" if tag.endswith("S") else "U_PSM") / "final.pt"
    return ROOT / tag / "final.pt"


def last(m, x, mask):
    r = m.read
    n, c = mask.shape[:2]
    v = x.mT.unflatten(-1, (12, 16)).masked_fill(mask[..., None], 0)
    e = m.encoder(v, output_hidden_states=False).last_hidden_state[:, :, -1]
    ok = (~mask).repeat_interleave(16, -1)
    raw = v.flatten(-2)
    past = r.history(raw, ok)
    if m.cell == "Own":
        out = past[..., -16:] + m.head(e)
        return out, out
    if m.cell not in ("C", "D"):
        raise ValueError(m.cell)
    y = (raw - past) * ok
    idx = r.index[-1]
    keep = ok[:, :, idx]
    alpha = e.new_zeros((n, 1)) if m.cell == "C" else r.order(e.mean(1)).sigmoid()
    phase = -math.pi / 2 * alpha * r.modes

    def transform(z):
        kernel = torch.einsum("if,bf,jf->bij", r.basis, z, r.basis)
        return torch.einsum("bclt,bft->bclf", y[:, :, idx], kernel).unflatten(
            -1, (4, 4)
        )

    coef = torch.cat((transform(phase.cos()), transform(phase.sin())), -1).permute(
        0, 3, 1, 2, 4
    )
    lag = (
        (idx[0, 0] - idx[:, 0])
        .float()
        .div(32)[None, None, None, :, None]
        .expand(n, 4, c, -1, -1)
    )
    token = torch.cat(
        (
            coef,
            keep[:, None].expand(-1, 4, -1, -1, -1),
            lag,
            e[:, None, :, None, :].expand(-1, 4, -1, 7, -1),
        ),
        -1,
    ).flatten(2, 3)
    k = r.key(token) + r.band[None, :, None, :]
    q = r.query(e)[:, None] + r.band[None, :, None, :]
    ids = torch.arange(c, device=x.device)
    allowed = keep.any(-1).flatten(1)[:, None, :] & (
        ids[:, None] != ids.repeat_interleave(7)[None, :]
    )
    bias = r.guide_bias(y, ok).masked_fill(~allowed, -torch.inf)
    value = F.scaled_dot_product_attention(
        q, k, r.value(token), attn_mask=bias[:, None]
    )
    delta = r.output(
        (value.transpose(1, 2) * r.band_weight(e).softmax(-1)[..., None]).flatten(-2)
    )
    return past[..., -16:] + m.head(restore_read_range(e, delta)), past[
        ..., -16:
    ] + m.head(e)


def forward(m, x, mask):
    a, b = last(m, x, mask)
    c, d = last(m, x, ~mask)
    h = mask[..., -1, None]
    pred = torch.where(h, a, c)
    obs = x.mT[..., -16:]
    emb = m.encoder.patch_embedding
    cos = F.cosine_similarity(emb(obs), emb(pred), dim=-1, eps=1e-8)
    return (
        ((obs[..., -1] - pred[..., -1]).abs() + (1 - cos)).mean(1),
        torch.where(h, b, d)[..., -1],
        pred[..., -1],
    )


def full(m, x, mask):
    v = m(x, mask, loss=False, diagnose=True)
    return v["score"], v["own"][:, :, -1, -1], v["reconstruction"][:, :, -1, -1]


def predict(m, x, fn=forward, masks=None):
    if masks is None:
        masks = evaluation_masks(x.shape[-1], x.device)
    z = [fn(m, x, h.expand(len(x), -1, -1)) for h in masks]
    s, o, j = [torch.stack(v).mean(0) for v in zip(*z)]
    return torch.stack(
        [s, (x[:, -1] - o).abs().mean(1), (x[:, -1] - j).abs().mean(1)], 1
    )


def validate(a, b):
    torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
    return (a - b).abs().max().item()


@torch.no_grad()
def run(tag, lane, lanes, *, root_dir=ROOT, model_path=None):
    from .innovation_train import load
    from .data import digest, write
    from .innovation_real import entries

    torch.set_num_threads(1)
    path = checkpoint(tag) if model_path is None else model_path
    m, ck = load(path)
    sha = digest(path)
    assert m.cell in ("Own", "C", "D") and (tag == "Z" or ck["step"] == 2000)
    root = root_dir / "banks" / tag
    root.mkdir(parents=True, exist_ok=True)
    size = 96
    width = 0

    def jobs():
        for task, get, panels, identity in entries("S" if tag.endswith("U") else "Z"):
            if not lanes:
                count = 6 if task == "SWAT" else 1
                for part in range(count):
                    lock = root / f"{task}_{part}.claim"
                    dest = root / (
                        task + ".json" if count == 1 else f"{task}_{part}of{count}.json"
                    )
                    if dest.exists():
                        continue
                    try:
                        lock.touch(exist_ok=False)
                    except FileExistsError:
                        continue
                    if not dest.exists():
                        yield task, get, panels, identity, part, count
                    lock.unlink()
            else:
                yield task, get, panels, identity, lane, lanes

    for task, get, panels, identity, part, count in jobs():
        path = root / (task + ".npz")
        if path.with_suffix(".json").exists():
            continue
        if task == "PSM" and tag == "BaseS" and root_dir == ROOT:
            panels = {"public": panels["public"]}
        lo = min(a for a, b in panels.values())
        hi = max(b for a, b in panels.values())
        start = lo + (hi - lo) * part // count
        stop = lo + (hi - lo) * (part + 1) // count
        if count > 1:
            path = root / f"{task}_{part}of{count}.npz"
            if path.with_suffix(".json").exists():
                continue

        def windows(i):
            return get(np.arange(i, i + size).clip(max=stop - 1))

        x = windows(start)
        if x.size(-1) != width:
            width = x.size(-1)
            static = x.clone()
            masks = evaluation_masks(width, x.device)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    result = predict(m, static, masks=masks)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = predict(m, static, masks=masks)
        begin = time.monotonic()
        pieces = []
        diff = 0.0
        for i in range(start, stop, size):
            static.copy_(windows(i))
            graph.replay()
            if i == start or i + size >= stop or (i - start) % (size * 512) == 0:
                diff = max(diff, validate(result, predict(m, static, full)))
            pieces.append(result.clone())
            if i == start + size * 30:
                torch.cuda.synchronize()
                print(
                    task, i, round(31 * size / (time.monotonic() - begin)), flush=True
                )
        data = torch.cat(pieces)[: stop - start].cpu().numpy()
        assert np.isfinite(data).all()
        elapsed = time.monotonic() - begin
        np.savez(path, values=data)
        write(
            path.with_suffix(".json"),
            dict(
                task=task,
                tag=tag,
                start=start,
                stop=stop,
                panels=panels,
                model=sha,
                input=identity,
                seconds=elapsed,
                sha=digest(path),
                error=diff,
            ),
        )
        print(task, len(data), elapsed, flush=True)


@torch.inference_mode()
def infer(checkpoint, windows, device="cpu", batch=16):
    """Standardized [N,192,C]. Columns official, own pure, joint pure."""
    if windows.ndim != 3 or windows.shape[1] != 192 or not np.isfinite(windows).all():
        raise ValueError("Expected finite [N,192,C] windows")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cell = state["model_type"].removeprefix("innovation_")
    if cell not in ("Own", "C", "D") or state["model_type"] != "innovation_" + cell:
        raise ValueError("Expected an innovation Own, C or D checkpoint")
    m = Joint(cell)
    m.load_state_dict(state["model"])
    m.to(device).eval()
    return torch.cat(
        [
            predict(m, b.to(device), full).cpu()
            for b in torch.as_tensor(windows, dtype=torch.float32).split(int(batch))
        ]
    ).numpy()


if __name__ == "__main__":
    if sys.argv[1] == "infer":
        np.save(sys.argv[4], infer(sys.argv[2], np.load(sys.argv[3]), *sys.argv[5:]))
    else:
        run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
