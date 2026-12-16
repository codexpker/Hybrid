"""Independent NREF loader. Same frozen QUERY and control scorer as U."""

import sys
import time
from pathlib import Path
import torch
import numpy as np
from ..dn_read_adapt import run as previous
from ..innovation_model import Joint
from .schedule import ROOT, PERMISSION
from .training import EXPECTED


def load(path, key, device):
    assert previous.digest(path) == key
    ck = torch.load(path, map_location="cpu", weights_only=True)
    z = previous.PLAN["z"][str(ck["seed"])]
    assert ck["model_type"] == "innovation_C" and ck["step"] == 2000
    assert ck["condition"] == "NREF" and ck["permission"] == PERMISSION
    assert ck["parent"] == z["checkpoint"] and ck["peer_information"] == "complete"
    assert ck["target_plan"] == EXPECTED[ck["domain"]] and ck["weight"] == float(
        z["weight"]
    )
    m = Joint("C")
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


class Reference(previous.Cell):
    @property
    def role(self):
        return self.kind

    @property
    def tag(self):
        return f"real_{self.seed}_NREF_{self.kind}"

    @property
    def endpoint(self):
        return ROOT / "train" / str(self.seed) / self.kind / "final.pt"

    @property
    def work(self):
        return ROOT / "score" / str(self.seed) / self.kind

    def net(self):
        key = previous.score.info(self.endpoint.with_name("done.json"))["checkpoint"]
        return load(self.endpoint, key, "cuda"), key


def ref(seed, domain):
    assert domain in EXPECTED
    return Reference(seed, "NREF", domain)


@torch.no_grad()
def predict(path, key, x, device="cpu"):
    net = load(path, key, device)
    assert (
        x.ndim == 3
        and len(x) > 0
        and x.shape[1] == 192
        and x.shape[2] > 1
        and np.isfinite(x).all()
    )
    masks = previous.score.evaluation_masks(x.shape[2], device)
    return (
        torch.cat(
            [
                previous.score.evidence(
                    net,
                    torch.tensor(x[j : j + 16], device=device, dtype=torch.float32),
                    masks,
                    True,
                )
                for j in range(0, len(x), 16)
            ]
        )
        .cpu()
        .numpy()
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "infer":
        _, _, path, key, x, out, device = sys.argv
        with open(out, "xb") as f:
            np.save(f, predict(Path(path), key, np.load(x, allow_pickle=False), device))
    else:
        for job in sys.argv[1:]:
            seed, domain = job.split(":")
            c = ref(int(seed), domain)
            while not c.endpoint.with_name("done.json").exists():
                time.sleep(5)
            previous.process(c)
