"""Run from the original data root. No evaluation labels imported by the driver."""

from pathlib import Path
import json
import copy
import time
import hashlib
import sys
import numpy as np
import torch
from ..lag_masked.data import Source, digest
from .own import Own, SCALES, normalize
from .detector import Detector
from .semantic_data import sample
from .loss import source, consistency

ROOT = Path("results/conditional_local_1217_v1")
PLAN = json.loads(
    (Path(__file__).parents[1] / "lag_masked/dn_read_adapt/plan.json").read_text()
)


def initialize(seed):
    ref = PLAN["z"][str(seed)]
    assert digest(ref["path"]) == ref["checkpoint"]
    state = torch.load(ref["path"], weights_only=True, map_location="cpu")["model"]
    m = Own()
    compatible = {
        k: state[k]
        for k, v in m.state_dict().items()
        if k in state and v.shape == state[k].shape
    }
    missing = m.load_state_dict(compatible, strict=False).missing_keys
    print("initialized", len(compatible), "new", missing)
    assert missing == ["valid.weight"]
    return m.cuda()


def signature(m, x):
    h = hashlib.sha256()
    for t in m.state_dict().values():
        h.update(t.detach().cpu().numpy().tobytes())
    with torch.no_grad():
        a, v, s = normalize(x, x.isfinite())
        for n in SCALES:
            for t in m(a, v, n):
                h.update(t.cpu().numpy().tobytes())
        h.update(s.cpu().numpy().tobytes())
    return h.hexdigest()


def run(seed, arm="full", probe=False):
    from ..lag_masked.time_adapt import Pool

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    folder = ROOT / ("probe" if probe else arm) / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    groups = Source().groups["fit"]
    anchor = sample(groups, np.random.default_rng(0), 0).x[:1]
    for stage in ["own", "Z", "S", "PSM", "SMD"] if arm == "full" else ["own", "Z"]:
        path = folder / (stage + ".pt")
        if path.exists() and not probe:
            continue
        target = stage in ("PSM", "SMD")
        replay = stage not in ("own", "Z")
        key = seed + {"own": 10000, "Z": 20000}.get(stage, 30000)
        rng = np.random.default_rng(key)
        torch.manual_seed(key)
        if stage == "own":
            m = initialize(seed)
        else:
            m = Detector(arm=arm).cuda()
            parent = torch.load(
                folder / ("Z.pt" if replay else "own.pt"),
                map_location="cpu",
                weights_only=True,
            )
            (m if replay else m.own).load_state_dict(parent["state"])
            if not replay:
                m.context.encoder.load_state_dict(m.own.encoder.state_dict())
            if replay:
                m.proto.requires_grad_(False)
                m.bias.requires_grad_(False)
            assert signature(m.own, anchor) == parent["signature"]
        if target:
            pool = Pool(stage)
            assert pool.identity["plan"] == PLAN["targets"][stage]
            teacher = copy.deepcopy(m).eval().requires_grad_(False)
        params = [p for p in m.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(
            params, lr=0.0001 if replay else 0.0003, weight_decay=0.0001
        )
        steps = 3 if probe else 500 if stage == "own" else 2000
        exposure = hashlib.sha256()
        counts = torch.zeros(3, device="cuda", dtype=torch.long)
        diagnostics = []
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        m.train()
        for i in range(steps):
            b = sample(groups, rng, i)
            exposure.update(b.x.cpu().numpy().tobytes())
            opt.zero_grad(set_to_none=True)
            torch.cuda.manual_seed(key * 10000 + i)
            if stage == "own":
                x, v, _ = normalize(b.normal_reference[:4], b.observed[:4])
                loss = (
                    sum(
                        (((m(x, v, n)[0] - x[..., -n:]) ** 2) * v[..., -n:]).mean()
                        for n in SCALES
                    )
                    / 4
                )
            else:
                loss = source(m, b)
            loss.backward()
            if target:
                parts, c = consistency(
                    m, teacher, pool.get(pool.plan["u"][i]).mT.contiguous()
                )
                counts += c
                if i % 100 == 0 or i == steps - 1:
                    norms = []
                    for part in parts:
                        grads = torch.autograd.grad(
                            part, params, retain_graph=True, allow_unused=True
                        )
                        norms.append(
                            float(
                                sum(
                                    g.square().sum() for g in grads if g is not None
                                ).sqrt()
                            )
                        )
                    diagnostics.append(
                        [i, *norms, *c.tolist(), float(sum(parts).detach())]
                    )
                sum(parts).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            if target:
                with torch.no_grad():
                    for p, q in zip(m.parameters(), teacher.parameters()):
                        if p.requires_grad:
                            q.lerp_(p, 0.01)
            if i in (0, 2, 9) or (i + 1) % 100 == 0:
                print(
                    seed,
                    stage,
                    i + 1,
                    float(loss.detach()),
                    counts.tolist(),
                    round(time.monotonic() - start, 2),
                    torch.cuda.max_memory_allocated(),
                )
        state = m.state_dict()
        sig = signature(m.eval() if stage == "own" else m.own, anchor)
        if stage != "own" and arm != "joint":
            assert sig == parent["signature"]
        meta = dict(
            seed=seed,
            stage=stage,
            arm=arm,
            steps=steps,
            signature=sig,
            stream=exposure.hexdigest(),
            counts=counts.tolist(),
            diagnostics=diagnostics,
        )
        if target:
            s = torch.load(folder / "S.pt", map_location="cpu", weights_only=True)
            assert meta["stream"] == s["stream"]
            meta["delta"] = float(
                sum(
                    (p.cpu() - s["state"][k]).square().sum() for k, p in state.items()
                ).sqrt()
            )
        tmp = path.with_suffix(".tmp")
        torch.save(dict(**meta, state=state), tmp)
        tmp.replace(path)
        path.with_suffix(".json").write_text(
            json.dumps(dict(**meta, sha=digest(path)), indent=2)
        )
        print("saved", path)


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2], "--probe" in sys.argv)
