"""Paired self-supervision. No anomaly labels, validation tuning or QUERY access."""

from pathlib import Path
import json
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from .relation_evidence import OUT, SEEDS, feature
from .correspondence_predict import predict
import hashlib


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def checked(path):
    meta = json.loads(path.with_suffix(".json").read_text())
    assert digest(path) == meta["sha"]
    return np.load(path)


def iqr(x):
    return float(max(np.diff(np.quantile(x, [0.25, 0.75]))[0], 1.0e-6))


def branch(features, cfg):
    return (features / np.asarray(cfg["scale"])) @ np.asarray(cfg["weights"])


def scores(raw, features, cfg):
    e = branch(features, cfg)
    return raw + cfg["k"] * e


def train(seed):
    from .generic_structure import get
    from .guided_real import source_blocks
    from .data import gather, Source, write

    torch.set_num_threads(1)
    start = time.monotonic()
    model, sha = get("real", "Time", seed, "G")
    source = Source()
    plan, ph = source.schedule(seed, "adapt", 2000, 8)
    data = np.concatenate(
        [checked(OUT / f"fit{seed}_{d}.npy").reshape(2000, 8, 2, 4) for d in range(2)],
        1,
    )
    scale = np.maximum(np.quantile(data[:, :, 0], 0.75, axis=(0, 1)), 0.01)
    raw = []
    with torch.no_grad():
        for d in range(2):
            x = source.windows(
                d, plan[f"id{d}"][:32].ravel(), plan[f"end{d}"][:32].ravel()
            )
            raw.extend(
                predict(model, b)[:, 0].cpu().numpy()
                for b in torch.tensor(x, device="cuda").split(32)
            )
        record, ends = list(source_blocks())[-1]
        cal = gather(record, ends)
        cal_r = np.concatenate(
            [feature(b, pair=True).cpu().numpy() for b in cal.split(32)]
        )
        cal_m = np.concatenate(
            [predict(model, b)[:, 0].cpu().numpy() for b in cal.split(32)]
        )
    k = iqr(np.concatenate(raw)) / iqr((data[:32, :, 0] / scale).mean(-1))
    curve = []

    def paired(x):
        return torch.tensor((x[:, :, 1] - x[:, :, 0]) / scale, dtype=torch.float64)

    src = paired(data)
    pre = None
    for stage in ("Z", "S", "PSM", "SMD"):
        theta = torch.zeros(4, dtype=torch.float64, requires_grad=True)
        if stage != "Z":
            with torch.no_grad():
                theta.copy_(pre)
        opt = torch.optim.Adam([theta], lr=0.01)
        target = None
        if stage in ("PSM", "SMD"):
            target = paired(
                checked(OUT / (stage + "_adapt.npy")).reshape(2000, 16, 2, 4)
            )
        for i in range(2000):
            opt.zero_grad()
            w = theta.softmax(0)
            loss = F.softplus(-src[i] @ w).mean()
            add = (
                F.softplus(-target[i] @ w).mean()
                if target is not None
                else theta.new_zeros(())
            )
            (loss + add).backward()
            if i % 100 == 0 or i == 1999:
                curve.append(
                    [
                        stage,
                        i + 1,
                        loss.item(),
                        add.item(),
                        theta.grad.norm().item(),
                        *w.detach().numpy(),
                    ]
                )
            opt.step()
        if stage == "Z":
            pre = theta.detach().clone()
        cfg = dict(
            stage=stage,
            seed=seed,
            model=sha,
            source_plan=ph,
            scale=scale.tolist(),
            k=k,
            weights=theta.softmax(0).tolist(),
            logits=theta.tolist(),
            target_plan=None
            if target is None
            else json.loads((OUT / (stage + "_adapt.json")).read_text())["plan"],
        )
        v = branch(cal_r, cfg)
        init = dict(cfg, weights=[0.25] * 4)
        cfg["thresholds"] = {
            key: float(np.sort(y)[int(np.ceil(0.95 * (len(y) + 1))) - 1])
            for key, y in dict(
                base=cal_m,
                uniform=scores(cal_m, cal_r[:, 0], init),
                relation=v[:, 0],
                combined=cal_m + k * v[:, 0],
            ).items()
        }
        cfg["holdout_gap"] = float((v[:, 1] - v[:, 0]).mean())
        cfg["holdout_wins"] = float((v[:, 1] > v[:, 0]).mean())
        print(stage, seed, k, cfg["weights"], cfg["holdout_gap"])
        write(OUT / f"{seed}_{stage}.json", cfg)
    import pandas as pd

    pd.DataFrame(
        curve,
        columns=[
            "stage",
            "step",
            "source",
            "target",
            "grad",
            "endpoint",
            "abs",
            "sum",
            "diff",
        ],
    ).to_csv(OUT / f"curve{seed}.csv", index=False)
    print("seconds", time.monotonic() - start)


def load_head(path, base):
    from .innovation_model import Joint

    cfg = json.loads(Path(path).read_text())
    assert digest(base) == cfg["model"]
    model = Joint("C")
    model.load_state_dict(
        torch.load(base, map_location="cpu", weights_only=False)["model"]
    )
    return model.eval(), cfg


@torch.no_grad()
def infer(model, cfg, x):
    from .model import evaluation_masks

    raw = predict(model, x, masks=evaluation_masks(x.size(-1), x.device))[:, 0]
    values = feature(x)
    rel = (
        values.double() / values.double().new_tensor(cfg["scale"])
    ) @ values.double().new_tensor(cfg["weights"])
    return torch.stack((raw, rel, raw + cfg["k"] * rel), 1)


if __name__ == "__main__":
    if sys.argv[1] == "infer":
        _, _, head, ck, input_file, output_file = sys.argv
        model, cfg = load_head(head, ck)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        x = torch.tensor(np.load(input_file), dtype=torch.float32, device=device)
        np.save(
            output_file,
            torch.cat([infer(model, cfg, b) for b in x.split(32)]).cpu().numpy(),
        )
    else:
        train(SEEDS[int(sys.argv[1])])
