"""Restart all arms from the same read-only adaptation parent."""

from pathlib import Path
from hashlib import sha256
import sys
import json
import time
import torch
from ..preserved_own_read import training as base
from ..time_adapt import Pool
from ..data import digest, write

dn = base.dn
root = Path("results/lag_masked_dn_read_adapt_v1")
plan = json.loads(Path(__file__).with_name("plan.json").read_text())


def start(seed):
    dn.tr.E.configure(44000 + seed)
    z = plan["z"][str(seed)]
    path = Path(z["path"])
    assert digest(path) == z["checkpoint"]
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert (ck["condition"], ck["seed"], ck["step"]) == ("DN-Read", seed, 2000)
    assert all(ck[k] == z[k] for k in ["config", "plan", "stream"]) and ck[
        "weight"
    ] == float(z["weight"])
    m = base.FullPeers("C")
    m.load_state_dict(ck["model"])
    m.cuda().eval()
    for k, p in m.named_parameters():
        p.requires_grad_(base.active(k, "DN-Read"))
    params = [p for p in m.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params) == 8345
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4)
    assert not opt.state
    return m, params, opt, z


def run(seed, arm, test=False, *, reference=None):
    assert arm in ("S", "PSM", "SMD")
    src = base.source(seed)
    m, params, opt, z = start(seed)
    if reference is None:
        pool = None if arm == "S" else Pool(arm)
    else:
        assert not test and arm in ("PSM", "SMD")
        pool, metadata, directory = reference
    if pool:
        assert pool.identity["plan"] == plan["targets"][arm]
    frozen = base.signature(m, "DN-Read")
    baseline = torch.cat([p.detach().flatten() for p in params])
    edits, masks, targets = sha256(), sha256(), sha256()
    stream = dn.inputs(dn.Cell("real", seed, "Normal"))
    checks = []
    if not test:
        if reference is None:
            assert (root / "zero.json").exists()
        dst = (root if reference is None else directory) / "train" / str(seed) / arm
        dst.mkdir(exist_ok=False, parents=True)
        log = (dst / "curve.jsonl").open("x")
    tic = time.monotonic()
    clipped = 0

    def trace(_, args):
        sink.update(args[1].detach().cpu().numpy().tobytes())

    m.register_forward_pre_hook(trace)

    def verify(k):
        fixed = base.signature(m, "DN-Read")
        assert fixed == frozen
        delta = float(
            (torch.cat([p.detach().flatten() for p in params]) - baseline).norm()
        )
        assert (delta > 0) == (k > 0)
        for report in base.check_functions(m, data, ref, True):
            checks.append(dict(step=k, frozen=fixed, delta=delta, **report))

    for i in range(1 if test else 2000):
        blocks, items = next(stream)
        for block in blocks:
            for j in (0, 2):
                edits.update(block[j].tobytes())
        if i == 0:
            data = base.samples(items)
            ref = {k: base.functions(m, x) for k, x in data.items()}
            verify(0)
        rec = i == 0 or (i + 1) % 100 == 0
        opt.zero_grad(set_to_none=True)
        sink = masks
        row = dn.normal.ordinary(m, src, i, seed)
        masks.update(bytes([i % 5]))
        aux = dn.auxiliary(m, items, i, float(z["weight"]), rec)
        if rec:
            g = base.grads(m)
        target = None
        if pool:
            sink = targets
            with torch.random.fork_rng(devices=[0]):
                torch.manual_seed(seed * 1000000 + i * 10)
                target = dn.tr.E.fit_batch(
                    m,
                    pool.get(pool.plan["u"][i]),
                    0.0 if test else 1.0,
                    4,
                    eval_training=True,
                )
        if rec:
            gt = base.grads(m) - g
            assert all(p.grad is None for p in m.parameters() if not p.requires_grad)
            row.update(
                source_grad=float(g.norm()),
                target_grad=float(gt.norm()),
                target=target,
                DN=sum(a["all"] for a in aux) / 2,
                step=i + 1,
            )
        norm = float(
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        )
        clipped += int(norm > 1)
        opt.step()
        if test:
            return dict(
                delta=torch.cat([p.detach().flatten() for p in params]) - baseline,
                gradient=g,
                params=sha256(
                    torch.cat([p.detach().flatten() for p in params])
                    .cpu()
                    .numpy()
                    .tobytes()
                ).hexdigest(),
                source=masks.hexdigest(),
                edits=edits.hexdigest(),
                **row,
            )
        if i + 1 in (1, 1000, 2000):
            verify(i + 1)
            write(dst / "checks.json", checks)
        if rec:
            row.update(
                grad=norm,
                clip=min(1.0, 1 / (norm + 1e-6)),
                seconds=time.monotonic() - tic,
            )
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(seed, arm, i + 1, row["seconds"], flush=True)
    log.close()
    assert edits.hexdigest() == z["stream"]
    meta = dict(
        seed=seed,
        condition=arm,
        parent=z["checkpoint"],
        weight=float(z["weight"]),
        plan=z["plan"],
        stream=edits.hexdigest(),
        source_masks=masks.hexdigest(),
        target_masks=targets.hexdigest(),
        target_plan=plan["targets"].get(arm),
        peer_information="complete",
    )
    if reference is not None:
        original = json.loads(
            (root / "train" / str(seed) / arm / "done.json").read_text()
        )
        for key in [
            "source_masks",
            "stream",
            "target_masks",
            "target_plan",
            "parent",
            "plan",
            "weight",
        ]:
            assert meta[key] == original[key]
        meta.update(
            condition="NREF",
            domain=arm,
            permission=metadata["permission"],
            original_plan=metadata["original"],
            target_plan=metadata["target_plan"],
            schedule=metadata["file"],
        )
    end = dst / "final.pt"
    dn.tr.E.save(end, m, opt, 2000, **meta)
    write(
        dst / "done.json",
        dict(
            **meta,
            checkpoint=digest(end),
            path=end.as_posix(),
            steps=2000,
            active=8345,
            seconds=time.monotonic() - tic,
            peak=torch.cuda.max_memory_allocated(),
            code=dn.tr.E.CODE_SHA,
            clipped=clipped,
            curve=digest(log.name),
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "check":
        rows = [run(2025, arm, True) for arm in ("S", "PSM", "SMD")]
        for key in ["delta", "gradient"]:
            vs = [r.pop(key) for r in rows]
            for r, v in zip(rows, vs, strict=True):
                r[key + "_max"] = float((v - vs[0]).abs().max())
                r[key + "_relative"] = float((v - vs[0]).norm() / vs[0].norm())
        print(rows)
        for row in rows[1:]:
            assert row["target_grad"] == 0 and all(
                row[k] == rows[0][k] for k in ["source", "edits"]
            )
            for key in ["delta", "gradient"]:
                assert row[key + "_max"] < 1e-6 and row[key + "_relative"] < 1e-4
        write(root / "zero.json", rows)
    else:
        run(int(sys.argv[1]), sys.argv[2])
