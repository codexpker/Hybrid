"""Score new weights once, read archived peers and evaluate paired observations."""

from time import monotonic
import sys
import numpy as np
import pandas as pd
import torch
from .design import ROOT, ARMS, PAIRS, SOURCES
from ..time_generic_attribution.design import digest, info
from ..time_visibility import score
from ..visibility_generic.run import Entry


class DN(Entry):
    @property
    def endpoint(self):
        return ROOT / "train" / self.kind / str(self.seed) / "O-DN" / "final.pt"

    @property
    def work(self):
        return ROOT / "public" / str(self.seed) / "O-DN"

    @property
    def controlled(self):
        return ROOT / "controls" / f"{self.kind}{self.seed}"

    def net(self):
        from ..innovation_train import load

        key = digest(self.endpoint)
        assert info(self.endpoint.with_name("done.json"))["checkpoint"] == key
        net, z = load(self.endpoint)
        assert (
            net.cell == "C"
            and z["objective"] == "DN"
            and z["condition"] == self.arm == "O-DN"
        )
        assert (
            z["peer_information"] == "complete"
            and z["step"] == 2000
            and z["seed"] == self.seed
            and z["kind"] == self.kind
        )
        return net, key


def cell(kind, seed, arm):
    if arm == "O-DN":
        return DN(seed, arm, kind)
    return Entry(seed, arm, kind)


@torch.no_grad()
def held(kind, seed):
    from ..innovation_train import load
    from .training import predict, batch, tr, PLAN

    start = monotonic()
    saved = next(
        r for r in PLAN["parents"] if r["kind"] == kind and int(r["seed"]) == seed
    )
    models = {}
    for arm in ARMS:
        c = cell(kind, seed, arm)
        if arm == "O-N":
            assert digest(c.endpoint) == saved["opened"]
            m = load(c.endpoint)[0]
        else:
            m, sha = c.net()
            if arm == "O-G":
                assert sha == saved["generic"]
        models[arm] = m
    rows = []
    for d, name in enumerate(["TEP", "HAI"] if kind == "real" else ["Synthetic"]):
        path = tr.ROOT / kind / f"select{d}.npz"
        sha = digest(path)
        assert info(path.with_suffix(".json"))["sha"] == sha
        idx = np.load(path)["info"][:, 3].astype(int)
        assert len(idx) == 256
        for step, b in enumerate(tr.batches(kind, "select", d, 2)):
            clean, z, mask = batch(b, idx[2 * step : 2 * step + 2])
            h = tr.evaluation_masks(z.shape[-1], z.device)[step % 5].expand(
                len(z), -1, -1
            )
            target = clean.mT[..., -16:]
            for arm, net in models.items():
                new = predict(net, z, h)
                base = predict(net, clean, h)
                for group, where in [("edited", mask), ("peer", ~mask)]:
                    a, y, x = new[where], base[where], target[where]
                    # Unedited receivers have identical self inputs. All change enters via peers.
                    rows.append(
                        dict(
                            kind=kind,
                            seed=seed,
                            source=name,
                            bank=sha,
                            arm=arm,
                            step=step,
                            mask=step % 5,
                            group=group,
                            n=a.numel(),
                            clean=(y - x).square().mean().item(),
                            noisy=(a - x).square().mean().item(),
                            shift=(a - y).square().mean().item(),
                            amplitude=a.square().mean().item(),
                            clean_amplitude=y.square().mean().item(),
                        )
                    )
    f = ROOT / "held"
    f.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(f / f"{kind}{seed}.csv", index=False)
    print(kind, seed, "held", len(rows), monotonic() - start, flush=True)


def main(args):
    action, *opts = args
    if action == "controlled":
        from ..time_visibility.freeze import run

        kind, seed = SOURCES[int(opts[0])]
        c = cell(kind, seed, "O-DN")
        run(kind, seed, True, entry=c, modes=(1,))
        held(kind, seed)
    elif action == "score":
        score.worker(
            int(opts[0]), [cell(k, s, "O-DN") for k, s in SOURCES if k == "real"]
        )
    elif action == "infer":
        if len(opts) != 5:
            raise SystemExit("infer checkpoint sha256 windows.npy scores.npz cpu|cuda")
        score.infer(*opts[:4], full=True, device=opts[4], condition="O-DN")
    elif action == "evaluate":
        from ..time_visibility.evaluate import queue

        cells = [cell(k, s, a) for k, s in SOURCES if k == "real" for a in ARMS]
        queue(
            int(opts[0]),
            cache=ROOT / "posthoc",
            tables=ROOT / "release",
            cells=cells,
            pairs=PAIRS,
            arms=ARMS,
            archived=ARMS[:2],
            n_models=9,
        )
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main(sys.argv[1:])
