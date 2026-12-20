"""Frozen passes. No truth columns or event files before the seal."""

import sys, time
import numpy as np
import torch
from ..tf_five.numeric import numeric
from ..tf_five.score import chunk
from ..tf_five.training import Graph
from ..tf_adaptive.banks import other
from ..tf_multiscale.evaluate import select_data
from ..lag_masked.data import Source
from ..tf_frozen_1220.freeze import select
from .model import Parents, measure, fit, attach, NAMES
from .plan import ROOT, PRE, SRC, p, read, write, files, digest, real, SEEDS
from ..tf_local_v13 import banks


def close(x, y):
    diff = float(np.max(np.abs(x - y)))
    assert diff < 2e-5, diff
    return diff


class Runner:
    def __init__(self, net):
        self.net = net
        self.key = None
        self.checks = []

    def __call__(self, b, bs, alt=None):
        key = b.size(1), bs, alt is not None
        if self.key != key:
            self.g = None
            torch.cuda.empty_cache()
            arg = torch.randn(bs, b.size(1), 192, device="cuda")
            xs = [arg] if alt is None else [arg, arg.flip(0)]
            self.g = Graph(lambda *a: (self.net.forward(*a),), *xs)
            u = self.g(*xs)[0]
            expected = self.net.legacy(*xs)
            got = attach(u, self.net.gamma, measure(arg))[:, [0, 11]]
            self.checks.append(close(got.cpu().numpy(), expected.cpu().numpy()))
            self.key = key
        vals = []
        for i, x in enumerate(b.split(bs)):
            args = [chunk(x, bs)]
            if alt is not None:
                args.append(chunk(alt[i * bs : i * bs + len(x)], bs))
            vals.append(self.g(*args)[0][: len(x)])
        return torch.cat(vals)


def panels(name, get, j, source):
    m = source["m" + name]
    m = m[m[:, 8] >= 0]
    b = torch.from_numpy(source["x" + name]).cuda()
    x = get(m[:, 0].astype(int))
    torch.testing.assert_close(x, b[:, 0], rtol=0, atol=0, equal_nan=True)
    i = torch.arange(len(b), device=x.device)
    a = torch.tensor(m[:, 8], device=x.device).long()
    delta = 0.35 * torch.tensor(m[:, 9], device=x.device).float()
    for start in range(0, len(x), 128):
        part = m[start : start + 128]
        stages, scale, _, _, sender, lag = select(name, x[start : start + 128])
        for u, line in enumerate(part):
            rng = np.random.default_rng(
                np.random.SeedSequence([20261220, j, int(line[0]) - 191])
            )
            c = rng.choice(np.flatnonzero(stages[u, :, -1]))
            assert (
                c == line[8]
                and scale[u, c] == line[9]
                and sender[u, c] == line[12]
                and lag[u, c] == line[13]
            )
    ref = fit(x)[0]
    out = [x]
    for tag, length in [("eight", 8), ("six", 6), ("twelve", 12), ("ramp", 8)]:
        mask = ref.mask[i, a, -length:].all(1)
        profile = 1 if tag != "ramp" else torch.arange(1, 9, device=x.device) / 8
        for cell, sign in enumerate((1, -1), 1):
            edit = x.clone()
            edit[i, a, -length:] += sign * delta[:, None] * profile
            if tag == "eight":
                torch.testing.assert_close(
                    edit, b[:, cell], rtol=0, atol=0, equal_nan=True
                )
                assert mask.all()
            out.append(torch.where(mask[:, None, None], edit, x))
    return torch.stack(out, 1), torch.stack(
        [ref.mask[i, a, -n:].all(1) for n in (8, 6, 12, 8)], 1
    )


def detailed(x, bs):
    rows = []
    for b in x.flatten(0, 1).split(bs):
        values, local, parts, peak, diag, h, z = measure(b, detail=True)
        rows.append(
            tuple(v.cpu().numpy() for v in (values, local, parts, peak, diag, h, z))
        )
    out = {}
    for k, v in zip(
        ("w", "loc", "parts", "peak", "diag", "history", "end"), zip(*rows)
    ):
        t = np.concatenate(v).reshape(*x.shape[:2], *v[0].shape[1:])
        out[k] = (
            t if k in ("w", "loc") else t[:, :3] if k in ("parts", "peak") else t[:, 0]
        )
    return out


def injections(k, net, run):
    old = np.load(PRE / f"pred{k}.npz")
    a = np.load(PRE / "inputs.npz")
    err = []
    mode = "edits"
    folder = ROOT / mode / str(k)
    folder.mkdir(exist_ok=True, parents=True)
    total = 0
    for j, (t, _, origin, stamp, f) in enumerate(read(ROOT / "lock.json")["records"]):
        x, mask = panels(t, numeric(t, origin, stamp, f), j, a)
        bs = 2048 // x.size(2)
        if k == 2025:
            shared = detailed(x, bs)
            shared["raw64"] = (
                torch.cat(
                    [
                        measure(v.double())[:, 10]
                        for v in x[:, :3].flatten(0, 1).split(bs)
                    ]
                )
                .view(len(x), 3)
                .cpu()
                .numpy()
            )
            close(shared["w"][:, :3, 0], a["s" + t][:, :, 0])
            close(shared["w"][:, :3, 6], a["s" + t][:, :, 1])
            np.savez(folder / (t + ".shared.npz"), **shared, mask=mask.cpu().numpy())
        w = torch.cat([measure(b) for b in x.flatten(0, 1).split(bs)])
        base = run(x.flatten(0, 1), bs)
        scores = attach(base, net.gamma, w).view(len(x), 9, -1).cpu().numpy()
        err.append(close(scores[:, :3, [0, 11]], old[t][:, :, [0, 1]]))
        np.savez(folder / (t + ".npz"), scores=scores, w=w.cpu().numpy())
        total += len(x)
        print(t, total, max(err), flush=True)
    assert total == 6626
    return files(folder.glob("*.npz")), max(err)


def controlled(k, net, run):
    d = p.ROOT / f"scores/{k}/controlled"
    archive = np.load(d / "bank.npz")
    doc = read(d / "done.json")
    out = {}
    err = []

    def block(key, b, ids, swap=False):
        assert np.array_equal(ids, archive["receiver_" + key])
        x = torch.as_tensor(np.ascontiguousarray(b), device="cuda")
        y = x.flip(0) if swap else None
        bs = 96 if swap else 128
        z = x.reshape(-1, 8, 192)
        w = torch.cat([measure(h) for h in z.split(bs)])

        def score(name, base, v, labels):
            u = attach(base, net.gamma, v)
            vals = torch.cat([v, u], 1).view(*b.shape[:-2], -1).cpu().numpy()
            out[name] = vals
            ix = [
                labels.index(("sync." if name.startswith("sync") else "") + m)
                for m in ["Z0", p.F]
            ]
            ref = archive[("swap_" if name != key else "") + key][..., ix]
            err.append(close(vals[..., [12, 23]], ref))

        score(key, run(z, bs), w, doc["names"])
        if swap:
            alt = y.reshape_as(z)
            base = run(z, bs, alt)
            score("swap_" + key, base, w, doc["alternate"])
            direct = torch.cat(
                [measure(u, v) for u, v in zip(z.split(bs), alt.split(bs))]
            )
            score("sync_" + key, base, direct, doc["alternate"])

    for i in range(6):
        block(f"v13_{i}", *banks.weak("v13", i))
        print("weak", i, max(err), flush=True)
    b, ids, meta = other()
    assert np.array_equal(meta, archive["labels"])
    block("ctrl", b, ids)
    for tag in ["old", "v13"]:
        for i in range(6):
            for j in range(3):
                block(f"t_{tag}_{i}_{j}", *banks.timing(tag, i, j), True)
            print("lag", tag, i, max(err), flush=True)
    dest = ROOT / f"controlled{k}.npz"
    np.savez(dest, **out)
    return digest(dest), max(err)


def calibration(k, net):
    scores = []
    for _, x in select_data(Source()):
        for b in x.split(12):
            w = measure(b)
            y = attach(net.forward(b), net.gamma, w)
            close(y[:, [0, 11]].cpu().numpy(), net.legacy(b).cpu().numpy())
            scores.append(torch.cat((w, y), 1).cpu().numpy())
    scores = np.concatenate(scores)
    assert len(scores) == 511 and np.isfinite(scores).all()
    cuts = dict(zip(NAMES, np.quantile(scores.astype("f"), 0.95, axis=0).tolist()))
    for name, parent in zip(["Z0.Old", "F.Old"], ["Z0", p.F]):
        assert cuts[name] == real.cutoffs(k, parent)[0], (
            cuts[name],
            real.cutoffs(k, parent)[0],
        )
    return cuts


def full(k):
    n = Parents(k)
    run = Runner(n)
    cuts = calibration(k, n)
    info = dict(gamma=[float(g) for g in n.gamma], cuts=cuts)
    write(ROOT / f"cal{k}.json", info)
    info["injected"] = injections(k, n, run)
    info["controlled"] = controlled(k, n, run)
    info["reload"] = run.checks
    return info


def cache(folder, path, ledger, names):
    d = folder / path
    doc = read(d / "done.json")
    assert digest(d / "scores.npy") == doc["sha"] == ledger[path]
    return np.load(d / "scores.npy", mmap_mode="r")[
        :, [doc["names"].index(n) for n in names]
    ]


def public():
    nets = {k: Parents(k) for k in SEEDS}
    ledgers = [
        {e["path"]: e["sha"] for e in read(path)["entries"]}
        for path in (p.base.ROOT / "sealed.json", p.prior.ROOT / "raw.json")
    ]
    result = {}
    for j, (name, (lo, hi), origin, stamp, f) in enumerate(
        read(ROOT / "lock.json")["records"]
    ):
        get = numeric(name, origin, stamp, f)
        stop = max(hi, real.axis(2025, "query").get(name, {}).get("hi", hi))
        parts = []
        check = []
        for i in range(lo, stop, 384):
            x = get(np.arange(i, min(i + 384, stop)))
            parts.append(measure(x))
            if i == lo:
                size = 2048 // x.size(1)
                _, l, h = real.axis(2025, "public")[name]["parts"][0]
                used = min(h - l, size)
                sample = chunk(x[:used], size)
                for k, net in nets.items():
                    check.append(net.legacy(sample)[:used].cpu().numpy())
        w = torch.cat(parts)
        err = []
        scores = []
        for ix, k in enumerate(SEEDS):
            a = []
            for path, left, right in real.axis(k, "public")[name]["parts"] + (
                [real.axis(k, "query")[name]["parts"][-1]] if stop > hi else []
            ):
                z = cache(p.base.ROOT, path, ledgers[0], ["B2", "Z0.Z"])
                c = cache(
                    p.prior.ROOT,
                    path,
                    ledgers[1],
                    ["X", "O", "J", "coverage", "W", "W1", p.F],
                )
                a.append(np.column_stack([z, c])[left:right])
            data = torch.from_numpy(np.concatenate(a)).cuda()
            assert len(data) == len(w) == stop - lo, (name, len(data), len(w))
            err.append(close(w[:, [0, 6]].cpu().numpy(), data[:, 6:8].cpu().numpy()))
            q = data.new_zeros(len(w), 10)
            q[:, 7] = data[:, 2]
            q[:, 2:4] = data[:, 3:5]
            b = torch.where(data[:, 5] > 0, nets[k].scale.fixed(q), q[:, 7])
            y = attach(torch.stack([data[:, 0], b], 1), nets[k].gamma, w)
            ref = data[:, [1, 8]].cpu().numpy()
            err.append(close(y[:, [0, 11]].cpu().numpy(), ref))
            err.append(close(ref[: len(check[ix])], check[ix]))
            if stop > hi:
                qry = real.axis(k, "query")[name]
                err.append(
                    close(ref[qry["lo"] - lo :], real.get_scores(qry, ["Z0", p.F]))
                )
            err.append(
                close(
                    ref[: hi - lo],
                    real.get_scores(real.axis(k, "public")[name], ["Z0", p.F]),
                )
            )
            y[:, [0, 11]] = data[:, [1, 8]]
            scores.append(y.cpu().numpy())
        dest = ROOT / "axis" / (name + ".npz")
        dest.parent.mkdir(exist_ok=True)
        np.savez(dest, w=w.cpu().numpy(), scores=np.stack(scores))
        result[name] = dict(sha=digest(dest), worst=max(err), n=len(w))
        print(name, len(w), max(err), flush=True)
    return result


def seal():
    lock = read(ROOT / "lock.json")
    assert real.gate() == lock["v13"]
    scores = {}
    for name in ["public", "full2025", "full2026", "full2027"]:
        info = read(ROOT / (name + ".json"))
        assert info["lock"] == digest(ROOT / "lock.json")
        details = info["data"]
        if name == "public":
            for t, a in details.items():
                assert digest(ROOT / "axis" / (t + ".npz")) == a["sha"]
            assert len(details) == 67
        else:
            k = name[4:]
            assert details["controlled"][0] == digest(ROOT / f"controlled{k}.npz")
            assert details["injected"][0] == files((ROOT / "edits" / k).glob("*.npz"))
            assert all(np.isfinite(list(details["cuts"].values())))
        scores[name] = digest(ROOT / (name + ".json"))
    for t in real.axis(2025, "public"):
        path = ROOT / "edits"
        w = np.load(path / "2025" / (t + ".shared.npz"))["w"].reshape(-1, 12)
        for k in SEEDS:
            assert np.array_equal(w, np.load(path / str(k) / (t + ".npz"))["w"])
    banks_by_seed = [np.load(ROOT / f"controlled{k}.npz") for k in SEEDS]
    for key in banks_by_seed[0].files:
        assert all(
            np.array_equal(b[key][..., :12], banks_by_seed[0][key][..., :12])
            for b in banks_by_seed[1:]
        )
    write(
        ROOT / "seal.json",
        dict(stamp=time.time(), lock=digest(ROOT / "lock.json"), jobs=scores),
    )


@torch.no_grad()
def main():
    job = sys.argv[1]
    start = time.time()
    lock = read(ROOT / "lock.json")
    assert not (ROOT / "seal.json").exists()
    assert files([SRC / n for n in lock["code"]]) == lock["code"]
    if job == "seal":
        return seal()
    out = public() if job == "public" else full(int(job[4:]))
    write(
        ROOT / (job + ".json"),
        dict(
            data=out,
            lock=digest(ROOT / "lock.json"),
            seconds=time.time() - start,
            start=start,
            peak=torch.cuda.max_memory_allocated(),
        ),
    )


if __name__ == "__main__":
    main()
