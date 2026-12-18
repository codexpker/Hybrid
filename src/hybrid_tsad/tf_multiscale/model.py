import copy
import json
import hashlib
from pathlib import Path
import torch
from torch import nn
from ..conditional_local.own import SCALES, normalize
from ..conditional_local.detector import statistics
from ..conditional_response.features import reference
from ..conditional_response import train as parent
from ..lag_masked.model import evaluation_masks
from ..lag_masked.preserved_own_read import run
from ..lag_masked.data import digest

ROOT = Path("results/tf_multiscale_1218_v3")
DN = Path("results/lag_masked_preserved_own_read_v1/train/2025/DN-Read/final.pt")
STATES = ("T0", "A16", "R16", "AR16", "A-MS", "AR-MS")
READS = ("R16", "AR16", "AR-MS")
EXTRA = (4, 8, 32)
CFG = dict(
    parent="0506b869a6884d805a0f2bf2b1c6ed113e1e27b2",
    version=3,
    seed=2025,
    steps=2000,
    batch_per_source=8,
    micro=4,
    lr=0.0001,
    wd=0.0001,
    clip=1.0,
    tf="359c6e997ef6d45210af81d3406b203cc8be65e7276b2054ccaa2a1a34a45154",
    dn="fa90ce88f03b9ee6a0b92c572d9954e0305103bdda0f8d68ec3f4728543a8582",
    warm="ffdc5822a1571d05cc8e135d2c42149876341c2d57d8b8a37bb8c4133a4757f0",
    adapt="645f5ed8f54ba9d30292839b769bbfcb3f5d91057164735c5b9d083d6ce3baec",
    old="fd51d82eb1c76c2b0e2e6cb0ce37fe94b859cafb0cd1cb6efc15995a6553e66d",
    scalar=dict(steps=1200, lr=0.01, batch=8, clip=1.0, wd=0, groups=14),
    gate=dict(
        mean=0.005,
        SMD=15,
        SKAB=17,
        max_loss=0.005,
        max_rank_loss=0.02,
        timing=0.93,
        h=0.88,
        without37_positive=True,
        beat=["AR16", "Res4"],
    ),
    source_fpr=0.05,
    public_records=67,
)


def read(p):
    return json.loads(p.read_text())


def code():
    h = Path(__file__).parent
    return {
        str(f.relative_to(h.parent)): hashlib.sha256(
            f.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        for f in [
            h / "model.py",
            h / "train.py",
            h / "checks.py",
            h.parent / "conditional_local/detector.py",
            h.parent / "conditional_local_events/detector.py",
        ]
    }


def extract():
    legacy = run.network(DN, CFG["dn"], "DN-Read", "cuda")
    state = {
        k: v
        for k, v in legacy.state_dict().items()
        if k.startswith(("encoder.", "head.", "read.ar.")) or k == "read.offset"
    }
    torch.save(state, ROOT / "own16.pt")
    return legacy


class Extension(nn.Module):
    def __init__(self, head, ar):
        super().__init__()
        self.V = nn.Linear(16, 64, bias=False)
        nn.init.zeros_(self.V.weight)
        self.head_ms = copy.deepcopy(head)
        self.ar_ms = copy.deepcopy(ar)


class Own(nn.Module):
    def __init__(self):
        super().__init__()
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
        path = ROOT / "own16.pt"
        if (ROOT / "plan.json").exists():
            assert digest(path) == read(ROOT / "plan.json")["extracted"]
        state = torch.load(path, map_location="cpu", weights_only=True)
        state["offset"] = state.pop("read.offset")
        self.register_buffer("offset", state["offset"])
        state["ar.weight"] = state.pop("read.ar.weight")
        self.load_state_dict(state, strict=True)
        self.ext = Extension(self.head, self.ar)
        self.masks = {}

    def mask(self, c, device):
        if (c, device) not in self.masks:
            m = evaluation_masks(c, device)
            self.masks[c, device] = (
                ~torch.where(m[..., -1:], m, ~m)
            ).repeat_interleave(16, -1)
        return self.masks[c, device]

    def views(self, raw, v, n, hist=None):
        if hist is None:
            hist = self.mask(raw.size(1), raw.device)
        t = torch.arange(192, device=raw.device)
        visible = v[None] & (t < 192 - n) & (hist[:, None] | (t >= 176))
        clean = raw[None].masked_fill(~visible, 0).flatten(0, 1)
        visible = visible.flatten(0, 1)
        z = self.encoder.patch_embedding(clean.unflatten(-1, (12, 16)))
        head, ar = self.head, self.ar
        if n != 16:
            z = z + self.ext.V(visible.unflatten(-1, (12, 16)).float())
            head, ar = self.ext.head_ms, self.ext.ar_ms
        h = self.encoder.mlp_mixer_encoder(z, output_hidden_states=False)[0]
        idx = self.offset[1:, -n:].T
        pos = idx.clamp_min(0)
        present = visible[:, :, pos] & (idx >= 0)
        p = ar(torch.cat([clean[:, :, pos] * present, present.float()], -1)).squeeze(-1)
        return (p + head(h).flatten(-2)[..., -n:]).unflatten(0, (len(hist), len(raw)))

    def forward(self, raw, v, n):
        return self.views(raw, v, n).mean(0)


def raw_inputs(raw, v):
    x, v, s = normalize(raw, v)
    raw = raw.masked_fill(~v, 0)
    mean = raw[..., :160].sum(-1, True) / v[..., :160].sum(-1, True).clamp_min(1)
    return x, v, s, raw, mean


class Model(nn.Module):
    def __init__(self, states, training=None):
        super().__init__()
        assert digest(parent.ROOT / "TF/Z.pt") == CFG["tf"]
        self.tf = parent.load("TF")
        assert self.tf.outgoing is None
        self.own = Own()
        self.readers = nn.ModuleDict()
        self.states = tuple(states)
        for m in states:
            if m in READS:
                r = nn.ModuleDict(
                    {
                        k: copy.deepcopy(getattr(self.tf, k))
                        for k in ("edge", "lag", "band", "value")
                    }
                )
                self.readers[m] = r
                if m != training:
                    restore(r, m)
        if any(m.endswith("MS") for m in states) and training != "A-MS":
            restore(self.own.ext, "A-MS")
        self.cuda().eval().requires_grad_(False)
        if training:
            self.target(training).requires_grad_(True)

    def target(self, m):
        return self.own.ext if m == "A-MS" else self.readers[m]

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
            for key in self.states:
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
                rows[key].append(cache[token])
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


def restore(module, key):
    path = ROOT / key / "final.pt"
    assert digest(path) == read(path.with_suffix(".json"))["sha"]
    module.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True), strict=True
    )
