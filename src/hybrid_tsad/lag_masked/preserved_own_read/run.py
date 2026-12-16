"""Public/QUERY union, three fixed timing banks, and independent deployment."""

from pathlib import Path
import sys
import numpy as np
import torch
from ..time_visibility import score
from ..time_generic_attribution.design import digest, info
from .design import ARMS, PAIRS, SEEDS, ROOT, PARENTS


def network(checkpoint, sha, arm, device):
    from ..innovation_model import Joint

    if digest(checkpoint) != sha:
        raise ValueError("checkpoint digest")
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    seed = ck["seed"]
    assert arm in ARMS and ck["step"] == 2000 and ck["model_type"] == "innovation_C"
    if arm in ARMS[:2]:
        assert sha == PARENTS[seed]
    else:
        assert (
            ck["parent"] == PARENTS[seed]
            and ck["condition"] == arm
            and ck["objective"] == "DN"
        )
        assert ck["peer_information"] == "complete" and ck["kind"] == "real"
    m = Joint("C")
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


class Entry(score.Case):
    @property
    def generic_parent(self):
        return self.arm == "G-M0"

    @property
    def new(self):
        return not self.generic_parent

    @property
    def public_columns(self):
        return 3 if self.generic_parent else 7

    @property
    def full(self):
        return not self.generic_parent

    @property
    def tag(self):
        return "GenericS" if self.generic_parent else f"real_{self.seed}_{self.arm}"

    @property
    def endpoint(self):
        if self.arm in ARMS[:2]:
            return Path(
                f"results/lag_masked_generic_structure_v1/real/Time/{self.seed}/GenericS/final.pt"
            )
        return ROOT / "train" / str(self.seed) / self.arm / "final.pt"

    @property
    def work(self):
        return (
            self.endpoint.parents[1]
            if self.generic_parent
            else ROOT / "public" / str(self.seed) / self.arm
        )

    @property
    def controlled(self):
        return ROOT / "controls" / self.arm / f"real{self.seed}"

    def net(self):
        key = info(self.endpoint.with_name("done.json"))["checkpoint"]
        return network(self.endpoint, key, self.arm, "cuda"), key


@torch.no_grad()
def infer(arm, path, sha, data, out, device):
    m = network(path, sha, arm, device)
    x = np.load(data, allow_pickle=False, mmap_mode="r")
    assert x.ndim == 3 and x.shape[1] == 192 and x.shape[2] > 1 and np.isfinite(x).all()
    masks = score.evaluation_masks(x.shape[2], device)
    y = (
        torch.cat(
            [
                score.evidence(
                    m,
                    torch.tensor(x[i : i + 16], device=device, dtype=torch.float32),
                    masks,
                    arm != "G-M0",
                )
                for i in range(0, len(x), 16)
            ]
        )
        .cpu()
        .numpy()
    )
    with Path(out).open("xb") as f:
        np.savez(
            f,
            official=y[:, 0],
            own=y[:, 1],
            joint=y[:, 2],
            condition=arm,
            checkpoint=sha,
        )


def contrasts(x):
    return {a + "-" + b: x[a] - x[b] for a, b in PAIRS}


def main(action, *args):
    cells = [Entry(s, a) for s in SEEDS for a in ARMS]
    if action == "score":
        score.worker(int(args[0]), [c for c in cells if c.full])
    elif action == "controlled":
        from ..time_visibility.freeze import run

        lane = int(args[0])
        from time import sleep

        for c in cells[lane::4]:
            while not c.endpoint.with_name("done.json").exists():
                sleep(5)
            if not (c.controlled / "complete.csv").exists():
                run("real", c.seed, True, entry=c, modes=(int(c.full),))
    elif action == "collect":
        from ..visibility_generic.controls import collect

        collect(
            root=ROOT,
            arms=ARMS,
            entry=Entry,
            modes=None,
            sources=[("real", s) for s in SEEDS],
            changes=contrasts,
            archived=(),
        )
    elif action == "evaluate":
        from ..time_visibility.evaluate import queue

        queue(
            int(args[0]),
            cache=ROOT / "posthoc",
            tables=ROOT / "release",
            cells=cells,
            pairs=PAIRS,
            arms=ARMS,
            archived=(ARMS[0],),
            n_models=9,
        )
    elif action == "infer":
        if len(args) != 6:
            raise SystemExit(
                "infer ARM CHECKPOINT SHA256 WINDOWS.npy OUTPUT.npz cpu|cuda"
            )
        infer(*args)
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main(*sys.argv[1:])
