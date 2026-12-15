"""Innovation-conditioned masked reconstruction. No generator inputs."""

import torch
from torch import nn
from .model import mask_pair, restore_read_range, N, P
from .guided_model import Guided, GuidedRead


class PeerRead(GuidedRead):
    peers_only = True

    def guide_bias(self, y, valid):
        return super().guide_bias(y.detach(), valid)

    def history(self, y, valid):
        # Index 0 is only a placeholder for pre-window samples.
        idx = self.offset[1:].T
        pos = idx.clamp_min(0)
        present = valid[:, :, pos] & (idx >= 0)
        return self.ar(
            torch.cat([y[:, :, pos] * present, present.to(y.dtype)], -1)
        ).squeeze(-1)


class HistoryOnly(nn.Module):
    history = PeerRead.history

    def __init__(self, read):
        super().__init__()
        self.register_buffer("offset", read.offset)
        self.ar = read.ar


class Joint(Guided):
    def __init__(self, cell):
        assert cell in ("A", "B", "C", "D", "Own")
        super().__init__("B1time" if cell in ("A", "C") else "B1")
        self.model_type = "innovation_" + cell
        self.cell = cell
        self.read.__class__ = PeerRead
        self.read.ar = nn.Linear(12, 1, bias=False)
        nn.init.zeros_(self.read.ar.weight)
        if cell == "Own":
            self.read = HistoryOnly(self.read)

    def view(self, x, mask, details=False, *, diagnose=False):
        patches = x.mT.unflatten(-1, (N, P))
        clean = patches.masked_fill(mask[..., None], 0)
        h = self.encoder(clean, output_hidden_states=False).last_hidden_state
        y = clean.flatten(-2)
        valid = (~mask).repeat_interleave(P, -1)
        p = self.read.history(y, valid)
        if self.cell == "Own":
            prior = p.unflatten(-1, (N, P))
            out = prior + self.head(h)
            return out, dict(past=prior, own=out)
        a = (y - p) * valid if self.cell in ("C", "D") else y
        result = self.read(h, a, valid, details=details)
        delta, info = result if details else (result, {})
        prior = p.unflatten(-1, (N, P))
        out = prior + self.head(restore_read_range(h, delta))
        info["past"] = prior
        if diagnose or details:
            info["own"] = prior + self.head(h)
        return out, info

    def forward(self, x, mask=None, details=False, loss=True, diagnose=False):
        if mask is None:
            mask = mask_pair(len(x), x.size(-1), device=x.device)
        a, u = self.view(x, mask, details, diagnose=diagnose)
        b, v = self.view(x, ~mask, details, diagnose=diagnose)

        def join(x, y):
            return torch.where(mask[..., None], x, y)

        out = self.outputs(x, join(a, b), loss, views=(u, v))
        if loss:
            truth = x.mT.unflatten(-1, (N, P))
            ar = sum((z["past"] - truth).square().mean() for z in (u, v)) * 0.5
            out.update(native=out["loss"], history=ar, loss=out["loss"] + ar)
        if diagnose:
            for k in ("past", "own"):
                out[k] = join(u[k], v[k])
        return out
