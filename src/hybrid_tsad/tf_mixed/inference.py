"""Deployment folds r directly into the two existing betas."""

import hashlib
import sys
import torch
import numpy as np
from ..tf_pool.inference import Endpoint as B3
from ..tf_pool.scores import combine, weak, add
from .common import folder, read, digest
from ..tf_pool.common import folder as old


def state(net):
    h = hashlib.sha256()
    for k, x in [*net.named_parameters(), *net.named_buffers()]:
        h.update(k.encode())
        h.update(x.detach().cpu().numpy().tobytes())
    return h.hexdigest()


class Endpoint(B3):
    def __init__(self, y, arm="Z"):
        super().__init__(y, "B3")
        if arm != "Z":
            obj = read(folder(y) / "weights.json")
            assert obj["parent"] == digest(old(y) / "frozen.json") and obj[
                "network"
            ] == state(self.m)
            self.w[2:] = self.w.new_tensor(obj["fits"][arm]["beta"])


def feature(z, w, net):
    s, _, (p, eo, ej, o, j) = combine(z, net.w, net.m.tf.bias, True)
    return torch.stack([add(s, net.g, w), o, j, p, eo, ej, net.g * w, s], 1)


def components(net, x):
    z, _, ref, _ = net.m(x, detail=True)
    return feature(z[0], weak(ref)[0], net)


if __name__ == "__main__":
    y, arm, path, out = sys.argv[1:]
    m = Endpoint(int(y), arm)
    v = np.load(path)
    x = torch.as_tensor(v["x"], dtype=torch.float32, device="cuda")
    mask = (
        torch.as_tensor(v["valid"], dtype=torch.bool, device="cuda")
        if "valid" in v
        else x.isfinite()
    )
    assert x.shape == mask.shape and x.size(-1) == 192
    np.save(
        out,
        torch.cat([m(b, h) for b, h in zip(x.split(16), mask.split(16))]).cpu().numpy(),
    )
