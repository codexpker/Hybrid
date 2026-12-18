"""Seed-local TF and V3 components. back32 executes exactly one scale path per length."""

import copy
import torch
from torch import nn
from ..tf_multiscale import model as legacy
from ..tf_multiscale.model import (
    SCALES,
    raw_inputs,
    statistics,
    reference,
    READS,
    Extension,
    parent,
)
from .common import base, check, CFG, read, digest
from .backbone import config

STATES = ("T0", "AR16", "AR-MS")


def load(seed):
    if seed == 2025:
        assert digest(parent.ROOT / "TF/Z.pt") == legacy.CFG["tf"]
        return parent.load("TF")
    path = base(seed) / "TF/Z.pt"
    data = read(path.with_suffix(".json"))
    assert data["config"] == config(seed) and data["registration"] == check(seed)
    assert data["stream"] == CFG["tf_hash"] and digest(path) == data["sha"]
    model = parent.attach(parent.Detector(), "TF")
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert state["signature"] == config(seed)["own_signature"]
    model.load_state_dict(state["state"], strict=True)
    return model.cuda().eval()


class Own(legacy.Own):
    def __init__(self, seed):
        nn.Module.__init__(self)
        # No legacy peer module or score is loaded into this path.
        from ..lag_masked.model import PatchDetectorConfig, PatchMixerContrastEncoder

        cfg = PatchDetectorConfig(
            window_length=192,
            patch_length=16,
            d_model=64,
            num_layers=3,
            num_channels=1,
            mode="common_channel",
            dropout=0.2,
            instance_normalization=False,
            remove_anomaly=False,
            device="cpu",
        )
        self.encoder = PatchMixerContrastEncoder(cfg)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(64, 16))
        self.ar = nn.Linear(12, 1, bias=False)
        ROOT = base(seed)
        path = ROOT / "own16.pt"
        if seed == 2025:
            assert digest(path) == read(ROOT / "plan.json")["extracted"]
        else:
            assert digest(path) == read(ROOT / "checks.json")["extracted"]
        state = torch.load(path, map_location="cpu", weights_only=True)
        state["offset"] = state.pop("read.offset")
        self.register_buffer("offset", state["offset"])
        state["ar.weight"] = state.pop("read.ar.weight")
        self.load_state_dict(state, strict=True)
        self.ext = Extension(self.head, self.ar)
        self.masks = {}


class Model(legacy.Model):
    def __init__(self, seed, states, training=None):
        nn.Module.__init__(self)
        self.tf = load(seed)
        assert self.tf.outgoing is None
        self.own = Own(seed)
        self.readers = nn.ModuleDict()
        self.states = tuple(states)
        for m in dict.fromkeys("AR-MS" if k == "back32" else k for k in states):
            if m in READS:
                r = nn.ModuleDict(
                    {
                        k: copy.deepcopy(getattr(self.tf, k))
                        for k in ("edge", "lag", "band", "value")
                    }
                )
                self.readers[m] = r
                if m != training:
                    restore(seed, r, m)
        if (
            any(m.endswith("MS") or m == "back32" for m in states)
            and training != "A-MS"
        ):
            restore(seed, self.own.ext, "A-MS")
        self.cuda().eval().requires_grad_(False)
        if training:
            self.target(training).requires_grad_(True)

    def forward(self, raw, observed=None, *, detail=False, alternate=None):
        x, v, s, raw, m = raw_inputs(
            raw, raw.isfinite() if observed is None else observed
        )
        tf = self.tf
        prepared = (tf.context(x, v, 32)[1], *statistics(x, v, False))
        A, sup, diff, stats, legal = tf.graph(
            x, v, return_pairs=True, prepared=prepared
        )
        ref = reference(raw, v, stats, legal, alternate)
        graphs = {None: (A, sup, diff)}
        for key, r in self.readers.items():
            graphs[key] = tf.graph(x, v, reader=r, prepared=prepared)
        rows = {key: [] for key in self.states}
        for n in SCALES:
            shared = tf.prepare(x, v, n)
            replacement = None
            cache = {}
            for state in self.states:
                key = ("T0" if n == 32 else "AR-MS") if state == "back32" else state
                replace = key in ("A-MS", "AR-MS") or (
                    n == 16 and key in ("A16", "AR16")
                )
                if replace and replacement is None:
                    replacement = self.own(raw, v, n)
                reader = key if key == "AR-MS" or (n == 16 and key in READS) else None
                token = replace, reader
                if token not in cache:
                    details = []
                    e, mu, freq = tf.scale(
                        x,
                        v,
                        *graphs[reader],
                        n,
                        raw,
                        m,
                        s,
                        ref,
                        prepared=shared,
                        replacement=replacement if replace else None,
                        reader=None if reader is None else self.readers[reader],
                        details=details,
                    )
                    own = details[0][0]
                    cache[token] = (e, own, mu, freq)
                rows[state].append(cache[token])
        out = []
        for key in self.states:
            e = torch.stack([z[0] for z in rows[key]], 2)
            local, system = tf.classify(e)
            errors = torch.stack(
                [
                    torch.stack(
                        [s[..., 0] * (x[..., -1] - z[k][..., -1]) for k in (1, 2)], -1
                    )
                    for z in rows[key]
                ],
                2,
            )
            out.append(
                torch.cat(
                    [local[..., None], errors.masked_fill(~v[..., -1, None, None], 0)],
                    -1,
                )
            )
        values = torch.stack(out)
        return (values, rows, ref, s) if detail else values


def restore(seed, module, key):
    ROOT = base(seed)
    path = ROOT / key / "final.pt"
    assert digest(path) == read(path.with_suffix(".json"))["sha"]
    module.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True), strict=True
    )
