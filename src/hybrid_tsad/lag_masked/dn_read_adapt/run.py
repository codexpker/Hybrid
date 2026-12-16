"""Independent deployment and cached evaluation on the original QUERY."""

from pathlib import Path
import sys
import json
import time
import numpy as np
import torch
from ..time_visibility import score
from ..preserved_own_read.run import Entry as Parent
from ..data import digest, Target
from ..time_adapt import members
from ..innovation_model import Joint

ROOT = Path("results/lag_masked_dn_read_adapt_v1")
PLAN = json.loads(Path(__file__).with_name("plan.json").read_text())
SEEDS = (2025, 2026, 2027)
ARMS = ("S", "PSM", "SMD")
PAIRS = (("U", "S"), ("U", "Z"), ("S", "Z"))


def network(path, sha, device):
    assert digest(path) == sha
    ck = torch.load(path, map_location="cpu", weights_only=True)
    arm = ck["condition"]
    z = PLAN["z"][str(ck["seed"])]
    assert ck["model_type"] == "innovation_C" and ck["step"] == 2000
    assert ck["peer_information"] == "complete" and ck["weight"] == float(z["weight"])
    if arm == "DN-Read":
        assert sha == z["checkpoint"]
    else:
        assert (
            arm in ARMS
            and ck["parent"] == z["checkpoint"]
            and ck["target_plan"] == PLAN["targets"].get(arm)
        )
    model = Joint("C")
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


@torch.no_grad()
def predict(path, sha, x, device="cpu"):
    m = network(path, sha, device)
    assert x.ndim == 3 and x.shape[1] == 192 and x.shape[2] > 1 and np.isfinite(x).all()
    masks = score.evaluation_masks(x.shape[-1], device)
    return (
        torch.cat(
            [
                score.evidence(
                    m, torch.tensor(b, device=device, dtype=torch.float32), masks, True
                )
                for b in np.array_split(x, (len(x) + 15) // 16)
            ]
        )
        .cpu()
        .numpy()
    )


class Cell(score.Case):
    full = True

    @property
    def role(self):
        return self.kind if self.arm == "U" else self.arm

    @property
    def tag(self):
        return f"real_{self.seed}_" + ("DN-Read" if self.arm == "Z" else self.role)

    @property
    def endpoint(self):
        if self.arm == "Z":
            return Path(PLAN["z"][str(self.seed)]["path"])
        return ROOT / "train" / str(self.seed) / self.role / "final.pt"

    @property
    def work(self):
        if self.arm == "Z":
            return Parent(self.seed, "DN-Read").work
        return ROOT / "score" / str(self.seed) / self.role

    def net(self):
        key = score.info(self.endpoint.with_name("done.json"))["checkpoint"]
        return network(self.endpoint, key, "cuda"), key


def ctrl(c, m, sha):
    from ..time_visibility.freeze import g, observe

    g.setup(2025)
    g.timing.CLEAN = (*g.timing.CLEAN[:2], 2026137000)
    g.timing.BANKS = (*g.timing.BANKS[:2], ("confirm", 2026135000, 2026136000))
    masks = g.evaluation_masks(8, "cuda")
    for k, (lag, sig) in enumerate(g.STRATA):
        path = c.work / f"{k}.npz"
        if path.with_suffix(".json").exists():
            continue
        tic = time.monotonic()
        rows = {}

        def series(name, cells, order):
            rows[name + "_order"] = order
            rows[name + "1"] = np.stack(
                [observe(m, x, order, masks, lag, 1)[0] for x in cells]
            )

        for j in range(3):
            cells, perm, *_ = g.timing.inputs(j, lag, sig)
            series(f"time{j}", cells[:4], perm.argsort(1))
        x, order = g.batch(65000000 + k * 100000, 1024, k)
        series(
            "weak",
            [g.edit(x, order[:, [0, 4]], s * 0.35 * sig, 8) for s in (0, 1, -1)],
            order,
        )
        from ..time_generic_attribution.score import publish

        publish(
            path,
            dict(model=sha, k=k, lag=lag, noise=sig, seconds=time.monotonic() - tic),
            **rows,
        )


@torch.no_grad()
def process(c):
    m, sha = c.net()
    c.banks.mkdir(exist_ok=True, parents=True)
    score.holdout(c, m, sha)
    ctrl(c, m, sha)
    for domain in ("PSM", "SMD") if c.arm == "S" else [c.role]:
        graph = None
        for task in members(domain):
            path = c.banks / (task + ".npz")
            if path.with_suffix(".json").exists():
                continue
            t = Target(task)
            if graph is None:
                graph = score.Graph(m, t.x.shape[-1], True)
            score.chunk(
                c,
                sha,
                task,
                t.get,
                {"query": t.panels["query"]},
                t.identity["numeric"],
                0,
                1,
                graph,
                path,
            )
        del graph
    (c.work / "scored").write_text(sha)


def case(seed, role):
    return Cell(seed, "U" if role in ["PSM", "SMD"] else role, role)


def worker(lane):
    # One score writer for each checkpoint. Wait for training without touching it.
    tasks = [case(s, a) for s in SEEDS for a in ARMS]
    while True:
        if all((c.work / "scored").exists() for c in tasks):
            break
        for c in tasks[lane:] + tasks[:lane]:
            if (
                not c.endpoint.with_name("done.json").exists()
                or (c.work / "scored").exists()
            ):
                continue
            lock = c.endpoint.with_name("score.claim")
            try:
                lock.touch(exist_ok=False)
            except FileExistsError:
                continue
            try:
                if not (c.work / "scored").exists():
                    process(c)
            finally:
                lock.unlink()
            break
        else:
            time.sleep(5)


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "worker":
        worker(int(sys.argv[2]))
    elif sys.argv[1] == "infer":
        _, _, path, sha, input_, out, device = sys.argv
        with open(out, "xb") as f:
            np.save(
                f, predict(Path(path), sha, np.load(input_, allow_pickle=False), device)
            )
    else:
        process(case(int(sys.argv[1]), sys.argv[2]))
