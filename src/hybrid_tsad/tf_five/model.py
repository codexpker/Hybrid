"""One inherited B3 model. Enable gradients only through explicitly selected components."""

import torch
from torch import nn
from torch.nn import functional as F
from ..conditional_response.features import features
from ..tf_pool.inference import Endpoint
from ..tf_pool.scores import combine, add, weak
from ..tf_multiscale.train import frozen
from .plan import ROOT, READ, HEAD, digest, read


class LocalCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Linear(32, 32)
        self.out = nn.Linear(64, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, f, valid):
        m = valid.bool().flatten(1).unsqueeze(-1)
        h = F.gelu(self.local(f.flatten(1, 2).masked_fill(~m, 0)))
        count = m.sum(1)
        den = count.clamp_min(1).to(h.dtype)
        mean = h.masked_fill(~m, 0).sum(1) / den
        v = torch.where(
            (count > 0).unsqueeze(1), h.masked_fill(~m, -torch.inf), torch.zeros_like(h)
        )
        lme = v.logsumexp(1) - den.log()
        return (
            self.out(torch.cat([mean, lme], -1))
            .squeeze(-1)
            .masked_fill(count.squeeze(-1) == 0, 0)
        )


def local_inputs(z, ref, valid):
    l, a, b = z.unbind(-1)
    initial = torch.stack([l, a, b, a.abs(), b.abs()], -1).asinh()
    history = []
    for n in (4, 8, 16, 32):
        mask = ref.mask[..., -n:] & ref.ok[..., None]
        s = ref.z[..., -n:].masked_fill(~mask, 0)
        k = mask.sum(-1)
        root = k.clamp_min(1).sqrt()
        t = s.sum(-1) / root
        r = s.norm(dim=-1) / root
        cont = torch.stack(
            [
                t.asinh(),
                t.abs().asinh(),
                r.asinh(),
                k / n,
                ref.levels[..., 6].square(),
                (k > 0).float(),
            ],
            -1,
        )
        history.append(
            torch.cat(
                [
                    cont.masked_fill(k[..., None] == 0, 0),
                    features(ref, n, True)[..., -16:],
                ],
                -1,
            )
        )
    f = torch.cat(
        [
            initial,
            (initial[..., 3] - initial[..., 4])[..., None],
            torch.stack(history, 2),
            torch.eye(4, device=z.device).expand(*l.shape, 4),
        ],
        -1,
    )
    return f, valid[..., -1, None].expand_as(l)


def load(folder):
    p = folder / "final.pt"
    meta = read(folder / "done.json")
    assert meta["sha"] == digest(p) and meta["lock"] == digest(ROOT / "lock.json")
    return torch.load(p, map_location="cpu", weights_only=True)


class Detector(nn.Module):
    def __init__(self, seed, parent="Z0", arm="Z"):
        super().__init__()
        old = Endpoint(seed)
        self.m = old.m
        self.register_buffer("w", old.w)
        self.register_buffer("gamma", torch.tensor(old.g, device="cuda"))
        self.head = None
        if READ[parent]:
            self.reader.load_state_dict(load(ROOT / f"v9/{seed}/{READ[parent]}"))
        if parent in HEAD:
            self.head = LocalCorrection().cuda()
            self.head.load_state_dict(load(ROOT / f"v9/{seed}/{HEAD[parent]}"))
        if arm != "Z":
            self.reader.load_state_dict(load(ROOT / f"{parent}/{seed}/{arm}"))
        self.eval().requires_grad_(False)

    @property
    def reader(self):
        return self.m.readers["AR-MS"]

    def allow(self, stage):
        self.requires_grad_(False)
        if stage == "head":
            self.head.requires_grad_(True)
        else:
            for k in ("edge", "lag", "band") + (
                ("value",) if stage == "reader" else ()
            ):
                self.reader[k].requires_grad_(True)
        self.eval()
        params = [p for p in self.parameters() if p.requires_grad]
        assert (
            sum(p.numel() for p in params)
            == dict(reader=18073, head=1121, graph=9817)[stage]
        )
        return params

    def identity(self):
        return dict(
            frozen=frozen(self),
            allowed={
                k: list(p.shape) for k, p in self.named_parameters() if p.requires_grad
            },
        )

    def parts(self, z, ref):
        b2 = combine(z, self.w, self.m.tf.bias, True)[0]
        w, w1 = weak(ref)
        return add(b2, self.gamma, w), b2, w, w1

    def forward(self, x, observed=None, *, cache=False, off=False):
        v = x.isfinite() if observed is None else observed & x.isfinite()
        z, _, ref, _ = self.m(x, v, detail=True)
        h = self.parts(z[0], ref)[0]
        if cache or (self.head is not None and not off):
            f, valid = local_inputs(z[0], ref, v)
            if cache:
                return h, f, valid
            h = h + self.head(f, valid)
        return h


def new_head(seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return LocalCorrection().cuda().eval()


@torch.no_grad()
def signature(net, b):
    z, rows, r, _ = net.m(b, detail=True)
    own = torch.cat([a[1] for a in rows["back32"]], -1)
    long = torch.cat([a.flatten(2) for a in rows["back32"][-1]], -1)
    return [own, long, weak(r)[0], z[0, :, :, 3], net(b)]


def preflight(seed):
    from .stream import normal_plan
    from ..tf_multiscale.train import draw

    src, plan, _ = normal_plan(seed)
    b = draw(src, plan, 0, 0)
    net = Detector(seed)
    torch.testing.assert_close(net(b), Endpoint(seed)(b), rtol=0, atol=0)
    net.head = new_head(seed)
    net.allow("head")
    for x in (
        b,
        torch.zeros_like(b),
        torch.full_like(b, float("nan")),
        b[:, :1],
        b[:, :3].clone(),
    ):
        if x.shape[1] == 3:
            x[:, 0, -1] = float("nan")
            x[:, 1, 160:] = float("nan")
        h, f, v = net(x, cache=True)
        assert (
            f.shape[-2:] == (4, 32)
            and torch.isfinite(f).all()
            and torch.isfinite(h).all()
        )
        assert torch.equal(net(x), h)
        if x.shape[1] == 1:
            assert f[..., 6:28].count_nonzero() == 0
        torch.testing.assert_close(
            net(x), torch.cat([net(xx) for xx in x.chunk(2)]), atol=3e-4, rtol=3e-5
        )
    net.head.out.weight.data.fill_(0.02)
    h, f, v = net(b, cache=True)
    torch.testing.assert_close(net.head(f, v), net.head(f.flip(1), v.flip(1)))
    assert net.head(f, v & False).count_nonzero() == 0
    return True
