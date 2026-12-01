"""Time-aligned local directed lag evidence with a shared past-conditioned FRFT order."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .timeradar_history_context import HistoryConditionedTimeRadar
from .native_v_conditioning import load_native


LAGS = (1, 4, 8)


def lag_features(history, current, slope, *, history_edges=False):
    """Three self and three ordered cross discrepancies; last 16 samples, per lag."""
    # For current sample zero the predecessor is real past; all scored crops
    # start after the left edge, including in the oldest reference block.
    series = torch.cat((history, current), 1)[0]
    filtered = series[1:] + slope * (series[1:] - series[:-1])
    length = history.shape[1]
    ends = torch.arange(4, device=series.device) * 32 + length - 98
    # filtered[k] corresponds to original time index k+1. Exclusive reference
    # ends are H-97,H-65,H-33,H-1 in filtered coordinates.
    ends = ends + 1
    ends = torch.cat((ends, ends.new_tensor([len(filtered)])))
    index = ends[:, None] + torch.arange(-16, 0, device=series.device)
    def vectors(index):
        v = filtered[index]
        v = v - v.mean(1, keepdim=True)
        return v * (v.square().sum(1, keepdim=True) + .001).rsqrt()
    now = vectors(index)
    different = ~torch.eye(series.shape[1], dtype=torch.bool, device=series.device)
    result=[]
    for lag in LAGS:
        matrix = now.transpose(1, 2) @ vectors(index-lag)
        error = (matrix[-1] - matrix[:-1].mean(0)).square()
        for cross, values in enumerate((error.diagonal(), error[different])):
            count = math.ceil(.1*values.numel())
            if cross and history_edges:
                past = matrix[:-1]
                quality = past.mean(0).abs() - past.std(0, correction=0)
                indices = quality[different].topk(count).indices
                kept = values[indices]
            else:
                kept = values.topk(count).values
            result.append((kept.mean()+1e-8).sqrt())
    return torch.stack(result)


class UnifiedTimeRadar(HistoryConditionedTimeRadar):
    def __init__(self, native, *, history_edges=False):
        super().__init__(native)
        self.history_edges = history_edges
        self.order_offset = nn.Linear(self.history.width, 1)
        self.filter_slope = nn.Linear(self.history.width, 1)
        for module in (self.order_offset, self.filter_slope):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, history, current, *, history_start, current_start):
        if current.shape[-1]<2:
            raise ValueError("Ordered cross-variable score needs at least two variables")
        # Both hooks live only inside this individual B=1 native call.
        context = {}
        def capture(module, args, result):
            context["own"] = result[1]
        def rotate(module, args, base):
            offset = self.order_offset(context["own"].mean(0)).tanh()
            value = (torch.logit(base, eps=1e-6) + offset).sigmoid()
            context["order"] = value
            return value
        hp = self.history.register_forward_hook(capture)
        hr = self.native.net.register_forward_hook(rotate)
        try:
            _,copies = super().forward(history, current, history_start=history_start,
                                      current_start=current_start)
        finally:
            hr.remove()
            hp.remove()
        slope = .25*self.filter_slope(context["own"]).squeeze(-1).tanh()
        residual = lag_features(history,current,slope,history_edges=self.history_edges)
        v = copies.var(0, correction=1).mean(-1)[0,-1:]
        return copies, torch.cat((v,residual)), context["order"].reshape(())


def make_model(w, device="cuda", *, history_edges=False):
    torch.manual_seed(2025)
    return UnifiedTimeRadar(load_native(w,device),history_edges=history_edges).to(device).eval()


def score(z, b):
    relation = F.softplus(z[...,1:]-b) - F.softplus(-b)
    return .5*(z[...,0] + relation.mean(-1))


def edited_views(x, seed):
    """No circular donors. Both partitions get each edited marginal exactly once."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    channels = x.shape[-1]
    mask = torch.zeros(channels,dtype=torch.bool,device=x.device)
    mask[torch.randperm(channels,generator=g)[:channels//2].tolist()]=True
    t=torch.arange(100,device=x.device)
    envelope=x.new_zeros(100)
    envelope[67:98]=torch.linspace(0,torch.pi,31,device=x.device).sin().square()
    views=[x+envelope[None,:,None]*(x[:,(t+lag).clamp(0,99)]-x) for lag in (-4,4)]
    return (*views,torch.where(mask,views[0],views[1]),torch.where(mask,views[1],views[0]))
