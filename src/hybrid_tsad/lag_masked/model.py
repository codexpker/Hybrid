"""Complete MMA contrast encoder/head plus visible-only lag/fractional read."""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch_frft.dfrft_module import _get_dfrft_evecs, _dfrft_index
from .vendor.config import PatchDetectorConfig
from .vendor.contrast import PatchMixerContrastEncoder, contrastive_loss

W, P, N, D = 192, 16, 12, 64
LAGS = (0, 1, 2, 4, 8, 16, 32)
RANGE_EPS = 1e-4


def restore_read_range(encoded, increment):
    combined = encoded + increment
    reference = encoded.square().sum(-1, keepdim=True) + RANGE_EPS
    magnitude = combined.square().sum(-1, keepdim=True) + RANGE_EPS
    return combined * torch.sqrt(reference / magnitude)


def group_mean_values(value, visibility):
    """Replace each value by its mean within the same lag and full visibility."""
    batch, channels, patches, lags, _ = visibility.shape
    # Each P-point lag slice covers at most two P-aligned masking blocks.
    # The two endpoint bits therefore encode the full pattern at fixed patch/lag.
    pattern = visibility[..., 0].long() + 2 * visibility[..., -1].long()
    pattern = pattern.permute(0, 2, 3, 1)
    membership = (pattern[..., None, :] == torch.arange(1, 4, device=value.device)[:, None]).to(value.dtype)
    count = membership.sum(-1, keepdim=True)
    values = value.unflatten(-2, (channels, lags)).permute(0, 1, 4, 2, 3, 5)
    means = (membership.unsqueeze(3) @ values) / count.clamp_min(1).unsqueeze(3)
    grouped = membership.mT.unsqueeze(3) @ means
    singleton = (membership.mT @ count).unsqueeze(3) <= 1
    grouped = torch.where(singleton, values, grouped)
    return grouped.permute(0, 1, 3, 4, 2, 5).reshape(batch, patches, 4, channels * lags, -1)


def mask_pair(batch, channels, generator=None, device="cpu"):
    """Independent per-channel six-of-twelve masks, native MMA random policy."""
    noise = torch.rand(batch, channels, N, generator=generator, device=device)
    m = torch.zeros_like(noise, dtype=torch.bool)
    m.scatter_(-1, noise.argsort(-1)[..., :N//2], True)
    return m

def evaluation_masks(channels, device="cpu"):
    # Dataset identity and target labels never enter the mask plan.
    g = torch.Generator().manual_seed(1921605)
    return torch.stack([mask_pair(1, channels, g)[0] for _ in range(5)]).to(device)

class LagRead(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.order = nn.Sequential(nn.Linear(D, 32), nn.GELU(), nn.Linear(32, 1))
        self.query = nn.Linear(D, 16)
        self.key = nn.Linear(89, 16)
        self.value = nn.Linear(89, 16)
        self.band = nn.Parameter(torch.randn(4,16)*.02)
        self.band_weight = nn.Linear(D,4)
        self.output = nn.Linear(D,D,bias=False)
        nn.init.zeros_(self.output.weight)
        if self.arm == "global_order":
            # Consume exactly the same initialization draws as the full read.
            # Remove the unused MLP from both state_dict and optimizer.
            del self.order
            self.theta = nn.Parameter(torch.zeros(()))
        self.register_buffer("basis", _get_dfrft_evecs(P, approx_order=2, device="cpu").float())
        self.register_buffer("modes", _dfrft_index(P).float())
        index = torch.arange(N)[:,None,None]*P + torch.arange(P)[None,None,:] - torch.tensor(LAGS)[None,:,None]
        self.register_buffer("index", index.clamp(min=0))
        self.register_buffer("inside", (index>=0).all(-1))

    def forward(self, hidden, visible, valid, alpha_override=None, break_kv=False,
                details=False, permute_legal_value=False):
        # hidden B,C,N,D; raw visible and valid B,C,W. No original patch argument.
        b,c,_,_ = hidden.shape
        # Self control removes peer information from the order context as well as K/V.
        if self.arm == "global_order":
            alpha = self.theta.sigmoid().expand(b, N)
        else:
            alpha = self.order(hidden if self.arm=="self" else hidden.mean(1)).squeeze(-1).sigmoid()
        if self.arm in ("alpha0","alpha1","sync_time"):
            alpha = torch.full_like(alpha, float(self.arm=="alpha1"))
        if alpha_override is not None:
            alpha = torch.full_like(alpha, float(alpha_override))
        seg = visible[:,:,self.index] # B,C,N,L,P -- original-time slicing BEFORE rotation
        visibility = valid[:,:,self.index] & self.inside[None,None,:,:,None]
        seg = seg * visibility
        realphase = -math.pi/2*alpha[...,None]*self.modes
        if self.arm=="self":
            re = torch.einsum("if,bcnf,jf->bcnij",self.basis,realphase.cos(),self.basis)
            im = torch.einsum("if,bcnf,jf->bcnij",self.basis,realphase.sin(),self.basis)
            zr = torch.einsum("bcnlt,bcnft->bcnlf",seg,re)
            zi = torch.einsum("bcnlt,bcnft->bcnlf",seg,im)
        else:
            re = torch.einsum("if,bnf,jf->bnij",self.basis,realphase.cos(),self.basis)
            im = torch.einsum("if,bnf,jf->bnij",self.basis,realphase.sin(),self.basis)
            zr = torch.einsum("bcnlt,bnft->bcnlf",seg,re)
            zi = torch.einsum("bcnlt,bnft->bcnlf",seg,im)
        coef = torch.cat((zr.unflatten(-1,(4,4)),zi.unflatten(-1,(4,4))),-1)
        # B,N,band,C,L,8. Encoding is from this SAME masked view.
        coef = coef.permute(0,2,4,1,3,5)
        h = hidden.permute(0,2,1,3)[:,:,None,:,None,:].expand(-1,-1,4,-1,len(LAGS),-1)
        vis = visibility.permute(0,2,1,3,4)[:,:,None].expand(-1,-1,4,-1,-1,-1)
        lag = visible.new_tensor(LAGS).div(32)[None,None,None,None,:,None].expand(b,N,4,c,-1,-1)
        token = torch.cat((coef,vis.to(visible.dtype),lag,h),-1).flatten(3,4)
        key = self.key(token)+self.band[None,None,:,None,:]
        val = self.value(token)
        if self.arm == "group_mean":
            val = group_mean_values(val, visibility)
        # The intervention disrupts key/value association only, never joint variable relabeling.
        if break_kv:
            val = val.roll(1,dims=-2)
        q = self.query(hidden).permute(0,2,1,3)[:,:,None]+self.band[None,None,:,None,:]
        legal = visibility.any(-1).permute(0,2,1,3).flatten(-2)
        permutation_counts = None
        if permute_legal_value:
            if self.arm != "full" or break_kv:
                raise ValueError("Fixed legal permutation is a separate full-read intervention")
            from .attribution import legal_permutation
            val, permutation_counts = legal_permutation(
                {"value": val, "visibility": visibility, "legal": legal})
        if self.arm in ("lag0","sync_time"):
            legal = legal & (torch.arange(c*len(LAGS),device=legal.device)%len(LAGS)==0)
        allow = legal[:,:,None,None,:].expand(-1,-1,4,c,-1)
        if self.arm=="self":
            own = torch.arange(c,device=legal.device)
            allow = allow & (own[:,None]==own.repeat_interleave(len(LAGS))[None,:])[None,None,None]
        # Explicit zero fallback: SDPA returns zero with all-false boolean rows.
        read = F.scaled_dot_product_attention(q,key,val,attn_mask=allow,dropout_p=0.)
        weights = self.band_weight(hidden).softmax(-1).permute(0,2,3,1)
        read = (read*weights[...,None]).permute(0,3,1,2,4).flatten(-2)
        delta = self.output(read)
        if details:
            logits = q@key.mT/4
            attn = logits.masked_fill(~allow,-1e9).softmax(-1)*allow
            return delta,dict(alpha=alpha,attention=attn,legal=allow,delta=delta,
                              permutation_counts=permutation_counts)
        return delta

class MaskedDetector(nn.Module):
    def __init__(self, arm="base", *, restore_range=False, post_norm=None):
        super().__init__()
        if arm not in ("base","full","alpha0","alpha1","self","lag0","group_mean","sync_time","global_order"):
            raise ValueError(arm)
        self.arm=arm
        if post_norm not in (None, "l2", "layer_norm") or (post_norm and (restore_range or arm != "full")):
            raise ValueError("Choose one post-read operation on the full model")
        self.post_norm = post_norm
        if post_norm:
            self.model_type = post_norm
        self.restore_range = restore_range
        if restore_range:
            self.model_type = "range_restored"
        cfg=PatchDetectorConfig(window_length=W,patch_length=P,d_model=D,num_layers=3,
            num_channels=1,mode="common_channel",dropout=.2,instance_normalization=False,
            remove_anomaly=False,device="cpu")
        self.encoder=PatchMixerContrastEncoder(cfg)
        self.head=nn.Sequential(nn.Dropout(.2),nn.Linear(D,P,bias=True))
        self.read=None if arm=="base" else LagRead(arm)

    def view(self, x, mask, details=False, **intervention):
        patches=x.transpose(1,2).unflatten(-1,(N,P))
        masked=patches.masked_fill(mask[...,None],0)
        hidden=self.encoder(masked,output_hidden_states=False).last_hidden_state
        info={}
        if self.read is not None:
            visible=masked.flatten(-2)
            valid=(~mask)[...,None].expand(-1,-1,-1,P).flatten(-2)
            out=self.read(hidden,visible,valid,details=details,**intervention)
            delta,info=out if details else (out,{})
            if details:
                info["encoded"] = hidden
            hidden = restore_read_range(hidden, delta) if self.restore_range else hidden + delta
            if self.post_norm == "l2":
                hidden = F.normalize(hidden, p=2, dim=-1, eps=1e-12)
            elif self.post_norm == "layer_norm":
                hidden = F.layer_norm(hidden, (D,), eps=1e-5)
            if details:
                info["head_input"] = hidden
        return self.head(hidden),info

    def forward(self,x,mask=None,details=False,loss=True,**intervention):
        if x.shape[1]!=W:
            raise ValueError(f"Required complete {W}-point footprint, got {tuple(x.shape)}")
        if mask is None:
            mask=mask_pair(x.shape[0],x.shape[2],device=x.device)
        one,a=self.view(x,mask,details,**intervention)
        two,b=self.view(x,~mask,details,**intervention)
        recon=torch.where(mask[...,None],one,two)
        return self.outputs(x, recon, loss, views=(a,b))

    def outputs(self, x, recon, loss, views=()):
        patches=x.transpose(1,2).unflatten(-1,(N,P))
        # Original embeddings exist solely in the loss/score reference AFTER prediction.
        original=self.encoder.patch_embedding(patches)
        predicted=self.encoder.patch_embedding(recon)
        cosine=F.cosine_similarity(original,predicted,dim=-1,eps=1e-8)
        local=(patches-recon).abs()+(1-cosine)[...,None]
        result={"score":local[:,:,-1,-1].mean(1),"local":local,
                "reconstruction":recon,"views":views}
        if loss:
            rec=(patches-recon).square().mean()
            contrast=contrastive_loss(predicted,original,x.shape[0],x.shape[2])
            result.update(loss=rec+.005*contrast,mse=rec,contrast=contrast)
        return result

    def score(self,x,**intervention):
        masks=evaluation_masks(x.shape[2],x.device)
        return torch.stack([self(x,m[None].expand(x.shape[0],-1,-1),loss=False,
                                      **intervention)["score"] for m in masks]).mean(0)
