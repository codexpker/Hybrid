"""One union score bank. Existing anchors are read only."""

from pathlib import Path
import sys
from time import sleep, monotonic
import numpy as np
import torch
import pandas as pd
from ..preserved_own_read.run import Entry as Parent
from ..dn_read_adapt.run import ctrl
from ..time_visibility import score
from ..conditional_denoising import training as dn
from ..correspondence_data import batches
from .training import load
from .design import ARM, ROOT, ARMS, SEEDS, PAIRS, POLICY


class Entry(Parent):
    @property
    def endpoint(self):
        return (
            ROOT / "train" / str(self.seed) / ARM / "final.pt"
            if self.arm == ARM
            else super().endpoint
        )

    @property
    def work(self):
        return (
            ROOT / "public" / str(self.seed) / ARM if self.arm == ARM else super().work
        )

    def net(self):
        if self.arm != ARM:
            return super().net()
        key = score.info(self.endpoint.with_name("done.json"))["checkpoint"]
        return load(self.endpoint, key, "cuda"), key


@torch.no_grad()
def predict(path, key, x, device="cpu"):
    assert (
        x.ndim == 3
        and len(x) > 0
        and x.shape[1] == 192
        and x.shape[2] > 1
        and np.isfinite(x).all()
    )
    m = load(path, key, device)
    masks = score.evaluation_masks(x.shape[2], device)
    return (
        torch.cat(
            [
                score.evidence(
                    m,
                    torch.tensor(x[i : i + 16], device=device, dtype=torch.float32),
                    masks,
                    True,
                )
                for i in range(0, len(x), 16)
            ]
        )
        .cpu()
        .numpy()
    )


@torch.no_grad()
def mechanism(seed):
    c = Entry(seed, ARM)
    while not c.endpoint.with_name("done.json").exists():
        sleep(4)
    tic = monotonic()
    c.work.mkdir(exist_ok=True, parents=True)
    net, key = c.net()
    ctrl(c, net, key)
    models = {ARM: net, POLICY: Entry(seed, POLICY).net()[0]}
    rows = []
    for d, domain in enumerate(["TEP", "HAI"]):
        path = dn.tr.ROOT / "real" / f"select{d}.npz"
        sha = score.digest(path)
        ids = np.load(path)["info"][:, 3].astype(int)
        assert len(ids) == 256
        for j, b in enumerate(batches("real", "select", d, 8)):
            x, z, mask = dn.batch(b, ids[j * 8 : (j + 1) * 8])
            masks = score.evaluation_masks(x.size(-1), x.device)
            for arm, m in models.items():
                for name, v in [("clean", x), ("disturbed", z)]:
                    cache = dn.cache_last(m, v)
                    e = torch.stack(
                        [
                            (
                                dn.last_patch(m, v, h.expand(len(x), -1, -1), cache)
                                - x.mT[..., -16:]
                            )
                            .square()
                            .mean(-1)
                            for h in masks
                        ]
                    ).mean(0)
                    for group, sub in [
                        ("all", e),
                        ("selected", e[mask]),
                        ("other", e[~mask]),
                    ]:
                        rows.append(
                            dict(
                                seed=seed,
                                domain=domain,
                                arm=arm,
                                input=name,
                                group=group,
                                block=j,
                                sha=sha,
                                mse=sub.double().mean().item(),
                            )
                        )
    pd.DataFrame(rows).to_csv(c.work / "paired_holdout.csv", index=False)
    print(seed, "controls + paired SELECT seconds", monotonic() - tic, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    action, *args = sys.argv[1:]
    if action == "infer":
        path, key, data, out, device = args
        with open(out, "xb") as f:
            np.save(
                f, predict(Path(path), key, np.load(data, allow_pickle=False), device)
            )
    elif action == "score":
        score.worker(int(args[0]), [Entry(s, ARM) for s in SEEDS])
    elif action == "controls":
        for s in SEEDS:
            mechanism(s)
    elif action == "evaluate":
        from ..time_visibility.evaluate import queue

        queue(
            int(args[0]),
            cache=ROOT / "posthoc",
            tables=ROOT / "release",
            cells=[Entry(s, a) for s in SEEDS for a in ARMS],
            pairs=PAIRS,
            arms=ARMS,
            archived=ARMS[:-1],
            n_models=12,
        )
    else:
        raise ValueError(action)
