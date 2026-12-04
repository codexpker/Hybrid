"""Marginal-preserving, rank-two correlation in the frozen protected innovation law."""
import math
import torch
from torch import nn
from .peer_state import features, distribution
from .normal_evidence import score as parent_score
from .joint_trajectory import shift4, sender


class InnovationCorrelation(nn.Module):
    def __init__(self, parent):
        super().__init__()
        self.parent = parent.eval().requires_grad_(False)
        self.mapping = nn.Sequential(nn.Linear(48, 32), nn.GELU(), nn.Linear(32, 16))
        nn.init.normal_(self.mapping[-1].weight, std=.001)
        nn.init.zeros_(self.mapping[-1].bias)
        self.identity = parent.identity

    @torch.no_grad()
    def pack(self, x, details=False):
        # Parent gets the ORIGINAL complete window, unchanged.
        f, raw = features(self.parent.protected, x, True)
        stats, co = distribution(f, self.parent.flat, x.new_zeros(10), "peer")
        b, center, ix, gain, precision, e, design, y = raw
        residual = e - (design * co[..., None]).sum(-2)
        tau = f.split((13, 9, 4, 5, 1, 2, 2, 2, 1, 4, 16), -1)[5]
        factor = torch.linalg.cholesky(precision)
        z = (factor.mT @ residual[..., None]).squeeze(-1)
        h = x[:, :64].mT
        centered = h - h.mean(-1, True)
        n, c, _ = h.shape
        # Independent call on centered per-variable H; never mutate parent inputs.
        context = self.parent.encoder.encoded(centered.reshape(n*c, 1, 64))[0].reshape(n, c, 48)
        q, ld, prior, dims = stats.unbind(-1)
        out = dict(context=context, z=z, tau=tau, q=q, ld=ld, prior=prior,
                   dims=dims[:, 0], parent_score=parent_score(stats, x.new_zeros(3)))
        if details:
            offset=co[...,0,None]
            location=center+offset-gain[...,None]*shift4(sender(b+offset,ix))
            out.update(residual=residual, precision=precision, factor=factor,
                       mean=y-residual, location=location, normal_level=b+offset,
                       sender=ix, gain=gain, reference=b)
        return out

    def loadings(self, context, control="on"):
        raw = self.mapping(context).unflatten(-1, (8, 2))
        norm = torch.linalg.vector_norm(raw, dim=(-2, -1), keepdim=True)
        b = raw * (3 / norm.clamp_min(1e-12)).clamp(max=1)
        if control == "off":
            b = b * 0
        elif control == "shuffle":
            b = b.roll(-1, dims=1)
        elif control != "on":
            raise ValueError(control)
        return b

    @staticmethod
    def correction(z, b):
        # z:B,K,C,8. All small solves use double. u=Tz, NOT inverse(T)z.
        b, z = b.double(), z.double()
        tc = torch.linalg.cholesky(torch.eye(8,device=b.device,dtype=b.dtype)+b@b.mT)
        u = (tc[:, None] @ z[..., None]).squeeze(-1)
        m = torch.eye(2,device=b.device,dtype=b.dtype) + (b.mT @ b).sum(1)
        mf = torch.linalg.cholesky(m)
        projected = torch.einsum("bcir,bkci->bkr",b,u)
        solve = torch.cholesky_solve(projected.mT,mf).mT
        energy = u.square().sum((-1,-2)) - (projected*solve).sum(-1)
        old = z.square().sum((-1,-2))
        logdet = 2*mf.diagonal(dim1=-2,dim2=-1).log().sum(-1) - 2*tc.diagonal(dim1=-2,dim2=-1).log().sum((-1,-2))
        return energy-old, logdet, tc

    def score(self, packed, control="on", details=False):
        b = self.loadings(packed["context"],control)
        z = packed["z"][:,None]*packed["tau"].mT.sqrt()[...,None]
        delta, logdet, tc = self.correction(z,b)
        q, ld, lp, d = (packed[k].double() for k in ("q","ld","prior","dims"))
        logcomponents = lp - .5*(q+delta-ld+logdet[:,None]+d[:,None]*math.log(2*math.pi))
        result = -torch.logsumexp(logcomponents,-1)/d
        if details:
            return dict(score=result, b=b, delta_energy=delta, logdet_K=logdet,
                        component_logprob=logcomponents, posterior=logcomponents.softmax(-1), tc=tc)
        return result

    def forward(self, x, control="on", details=False):
        return self.score(self.pack(x),control,details)


def covariance_correlation(b):
    """Dense diagnostic only; not used for full-system training/scoring."""
    b=b.double()
    n,c,_,r=b.shape
    bf=b.reshape(n,c*8,r)
    tc=torch.linalg.cholesky(torch.eye(8,device=b.device,dtype=b.dtype)+b@b.mT)
    # Block diagonal T assembled differentiably for numerical checks.
    eye=torch.eye(c,device=b.device,dtype=b.dtype)
    t=torch.einsum("cd,bcij->bcidj",eye,tc).reshape(n,c*8,c*8)
    q=torch.eye(c*8,device=b.device,dtype=b.dtype)+bf@bf.mT
    left=torch.linalg.solve_triangular(t,q,upper=False)
    k=torch.linalg.solve_triangular(t,left.mT,upper=False).mT
    return k,t,q
