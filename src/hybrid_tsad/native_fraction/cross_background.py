"""Shared, directly trained multivariate detection logit and temporal pairing."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .model import FractionalDensity


class CrossBackground(nn.Module):
    def __init__(self, encoder=None):
        super().__init__()
        self.history = FractionalDensity("adaptive")
        self.history.decode = nn.Identity()
        self.copied = []
        if encoder is not None:
            state = self.history.state_dict()
            old = encoder.state_dict()
            self.copied = [k for k in state if k in old and old[k].shape == state[k].shape]
            self.history.load_state_dict({k: old[k] if k in self.copied else v for k, v in state.items()})
        self.history_projection = nn.Linear(48, 24)
        self.block_projection = nn.Linear(24, 24)
        self.lag = nn.Parameter(torch.randn(4, 24) * .02)
        self.null_key = nn.Parameter(torch.zeros(24))
        self.null_value = nn.Parameter(torch.zeros(24))
        self.fusion = nn.Sequential(nn.Linear(144, 48), nn.GELU(), nn.Linear(48, 24), nn.GELU())
        self.pool = nn.Linear(24, 1)
        self.head = nn.Linear(24, 1)
        nn.init.zeros_(self.head.bias)

    def block(self, chunk, mean, scale, re, im):
        z = (chunk - mean) / scale
        t = torch.cat((z @ re.mT, z @ im.mT, mean.asinh(), scale.log()), -1)
        return self.block_projection(self.history.token(t))

    def forward(self, x, details=False):
        h = x[:, :64].mT
        encoded, scale, re, im, order = self.history.encoded(h)
        mean = h.mean(-1, keepdim=True)
        tokens = torch.stack([self.block(x[:, 64-lag:72-lag].mT, mean, scale, re, im)
                              for lag in (0, 4, 8, 16)], 2)
        current = tokens[:, :, 0]
        q = self.history.qkv(current).chunk(3, -1)[0] + self.history_projection(encoded)
        _, k, v = self.history.qkv(tokens + self.lag).chunk(3, -1)
        b, c = x.size(0), x.size(2)
        keys = torch.cat((k.flatten(1, 2), self.null_key.expand(b, 1, -1)), 1)
        vals = torch.cat((v.flatten(1, 2), self.null_value.expand(b, 1, -1)), 1)
        logits = q @ keys.mT / math.sqrt(24)
        invalid = torch.zeros(c, c*4+1, device=x.device, dtype=torch.bool)
        ids = torch.arange(c, device=x.device)
        invalid[ids, ids*4] = True
        attn = logits.masked_fill(invalid[None], -torch.inf).softmax(-1)
        response = attn @ vals
        feat = self.fusion(torch.cat((encoded, current, response, current-response, current*response), -1))
        rho = (self.pool(feat).squeeze(-1) / math.sqrt(24)).softmax(-1)
        local = self.head(feat).squeeze(-1)
        score = (rho * local).sum(-1)
        if details:
            return dict(score=score, local=local, contribution=rho*local, weight=rho,
                        attention=attn, order=order, feature=feat)
        return score

    def history_embedding(self, h):
        encoded = self.history.encoded(h.mT)[0]
        return F.normalize(self.history_projection(encoded.mean(1)), dim=-1)

    def block_embedding(self, y):
        y = y.mT
        mean = y.mean(-1, keepdim=True)
        scale = (y.var(-1, correction=0, keepdim=True)+.01).sqrt()
        z = (y-mean)/scale
        summary = torch.cat((mean.asinh(), scale.log(), z.mean(-1, keepdim=True),
                             z.diff().abs().mean(-1, keepdim=True)), -1).mean(1)
        order = .05 + .9*self.history.order(summary).sigmoid()
        re, im = self.history.transform(order)
        return F.normalize(self.block(y, mean, scale, re, im).mean(1), dim=-1)

    def temporal(self, x, allowed, details=False):
        h = self.history_embedding(x[:, :64])
        y = self.block_embedding(x[:, 64:])
        logits = h @ y.mT / .2
        masked = logits.masked_fill(~allowed, -torch.inf)
        valid = allowed.sum(-1) > 1
        row = torch.logsumexp(masked, -1)-logits.diagonal()
        col = torch.logsumexp(masked.mT, -1)-logits.diagonal()
        loss = ((row+col)*.5*valid).sum()/valid.sum().clamp_min(1)
        if details:
            return loss, dict(valid=int(valid.sum()), negatives=int(allowed.sum()-len(x)))
        return loss
