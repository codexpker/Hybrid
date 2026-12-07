"""Frozen-weight diagnostics only. Never change formal models, scores or plans."""
import argparse,hashlib,json,math,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from .model import N,P,LAGS,evaluation_masks
from .data import ROOT,Source,Target,digest,write
from .engine import load,model_path

OUT=Path("results/lag_masked_attribution_v1")
SEED=2025
GROUPS={"frft":slice(0,8),"visibility":slice(8,24),"lag":slice(24,25),"sender":slice(25,89)}
VARIANTS=["full","bypass","old_roll","legal_permutation"]+[
    f"drop_{g}_{part}" for g in GROUPS for part in ("key","value","both")]

def checkpoint(mode):
    return model_path(SEED,"full")/"selected.pt" if mode=="Z" else model_path(SEED,"full",mode,"SWAT")/"final.pt"

def frozen(mode):
    m,_=load(checkpoint(mode));m.eval().requires_grad_(False)
    z=m if mode=="Z" else load(checkpoint("Z"))[0].eval().requires_grad_(False)
    return m,z.encoder.patch_embedding

def state_hash(m):
    h=hashlib.sha256()
    for name,x in m.state_dict().items():h.update(name.encode());h.update(x.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def components(m,x,recon,source_embed):
    patches=x.transpose(1,2).unflatten(-1,(N,P))
    absolute=(patches-recon).abs()[:,:,-1,-1]
    cosine=1-F.cosine_similarity(m.encoder.patch_embedding(patches),m.encoder.patch_embedding(recon),dim=-1,eps=1e-8)[:,:,-1]
    source_cos=1-F.cosine_similarity(source_embed(patches),source_embed(recon),dim=-1,eps=1e-8)[:,:,-1]
    return dict(absolute=absolute,cosine=cosine,score=absolute+cosine,
                source_embed_cosine=source_cos,source_embed_score=absolute+source_cos)

@torch.inference_mode()
def query(mode,batch=64):
    dst=OUT/"query"/mode
    if (dst/"receipt.json").exists():return
    start=time.perf_counter();target=Target("SWAT");m,source_embed=frozen(mode);before=state_hash(m)
    frames=[]
    hook=m.read.register_forward_pre_hook(lambda module,args:frames.append(args[0]))
    lo,hi=target.panels["query"];values={};max_sum_error=0.;max_bypass_error=0.;max_direct_error=0.
    try:
        for i in range(lo,hi,batch):
            ends=np.arange(i,min(i+batch,hi));x=target.get(ends);col={}
            for mask in evaluation_masks(x.shape[-1],x.device):
                mask=mask[None].expand(len(x),-1,-1);frames.clear()
                full=m(x,mask,loss=False)
                assert len(frames)==2
                bypass=torch.where(mask[...,None],m.head(frames[0]),m.head(frames[1]))
                for variant,recon in (("full",full["reconstruction"]),("bypass",bypass)):
                    c=components(m,x,recon,source_embed)
                    max_sum_error=max(max_sum_error,float((c["score"].mean(1)-full["score"]).abs().max()) if variant=="full" else 0.)
                    for k,v in c.items():col.setdefault(variant+"_"+k,[]).append(v.mean(1))
                col.setdefault("formal",[]).append(full["score"])
            for k,v in col.items():values.setdefault(k,[]).append(torch.stack(v).mean(0).cpu().numpy())
            if i==lo:
                max_direct_error=float((m.score(x)-torch.stack(col["formal"]).mean(0)).abs().max())
                zero=m.read.register_forward_hook(lambda module,args,out:torch.zeros_like(out))
                try:reference=m.score(x)
                finally:zero.remove()
                max_bypass_error=float((reference-torch.stack(col["bypass_score"]).mean(0)).abs().max())
            if (i-lo)%(batch*500)==0:print(json.dumps(dict(mode=mode,end=int(ends[-1]),seconds=time.perf_counter()-start)),flush=True)
    finally:hook.remove()
    out={k:np.concatenate(v) for k,v in values.items()};out["ends"]=np.arange(lo,hi)
    bank=ROOT/"banks"/str(SEED)/"full"/"SWAT"/mode
    old=json.loads((bank/"receipt.json").read_text());assert old["parent"]==digest(checkpoint(mode))
    assert digest(bank/"scores.npz")==old["bank"]
    with np.load(bank/"scores.npz") as z:reference=z[mode+"_query"]
    error=float(np.max(np.abs(out["formal"]-reference)))
    assert error<1e-5 and max_sum_error<1e-5 and max_bypass_error<1e-5 and max_direct_error<1e-5
    assert before==state_hash(m)
    dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/"components.npz",**out)
    write(dst/"receipt.json",dict(mode=mode,seed=SEED,task="SWAT",panels=dict(query=[lo,hi]),
        checkpoint=digest(checkpoint(mode)),source_embedding_checkpoint=digest(checkpoint("Z")),
        official_bank=old["bank"],bank=digest(dst/"components.npz"),input=target.identity["numeric"],
        max_formal_replay_error=error,max_component_identity_error=max_sum_error,
        max_cached_bypass_vs_zero_hook_error=max_bypass_error,max_direct_score_error=max_direct_error,
        all_parameters_frozen=True,state_unchanged=True,query_labels_read_during_extraction=False,
        batch=batch,seconds=time.perf_counter()-start,code=digest(__file__)))

def parts(r,hidden,visible,valid):
    b,c,_,_=hidden.shape
    alpha=r.order(hidden.mean(1)).squeeze(-1).sigmoid()
    visibility=valid[:,:,r.index]&r.inside[None,None,:,:,None]
    seg=visible[:,:,r.index]*visibility
    phase=-math.pi/2*alpha[...,None]*r.modes
    re=torch.einsum("if,bnf,jf->bnij",r.basis,phase.cos(),r.basis)
    im=torch.einsum("if,bnf,jf->bnij",r.basis,phase.sin(),r.basis)
    zr=torch.einsum("bcnlt,bnft->bcnlf",seg,re);zi=torch.einsum("bcnlt,bnft->bcnlf",seg,im)
    coef=torch.cat((zr.unflatten(-1,(4,4)),zi.unflatten(-1,(4,4))),-1).permute(0,2,4,1,3,5)
    h=hidden.permute(0,2,1,3)[:,:,None,:,None,:].expand(-1,-1,4,-1,len(LAGS),-1)
    vis=visibility.permute(0,2,1,3,4)[:,:,None].expand(-1,-1,4,-1,-1,-1)
    lag=visible.new_tensor(LAGS).div(32)[None,None,None,None,:,None].expand(b,N,4,c,-1,-1)
    token=torch.cat((coef,vis.to(visible.dtype),lag,h),-1).flatten(3,4)
    key=r.key(token)+r.band[None,None,:,None,:];value=r.value(token)
    q=r.query(hidden).permute(0,2,1,3)[:,:,None]+r.band[None,None,:,None,:]
    legal=visibility.any(-1).permute(0,2,1,3).flatten(-2)
    allow=legal[:,:,None,None,:].expand(-1,-1,4,c,-1)
    weight=r.band_weight(hidden).softmax(-1).permute(0,2,3,1)
    kg={g:F.linear(token[...,sl],r.key.weight[:,sl]) for g,sl in GROUPS.items()}
    vg={g:F.linear(token[...,sl],r.value.weight[:,sl]) for g,sl in GROUPS.items()}
    vg["value_bias"]=r.value.bias.expand_as(value)
    return dict(q=q,key=key,value=value,allow=allow,weight=weight,kg=kg,vg=vg,
                visibility=visibility,legal=legal,alpha=alpha)

def delta(r,a,key=None,value=None):
    z=F.scaled_dot_product_attention(a["q"],a["key"] if key is None else key,
         a["value"] if value is None else value,attn_mask=a["allow"],dropout_p=0.)
    return r.output((z*a["weight"][...,None]).permute(0,3,1,2,4).flatten(-2))

def attention(a,key=None):
    logits=a["q"]@(a["key"] if key is None else key).mT/4
    return logits.masked_fill(~a["allow"],-1e9).softmax(-1)*a["allow"]

def legal_permutation(a):
    vis=a["visibility"].cpu().numpy();b,c,n,l,_=vis.shape
    bits=(vis*(1<<np.arange(P))).sum(-1)
    perm=np.broadcast_to(np.arange(c*l),(b,n,c*l)).copy();counts=dict(legal_candidates=0,permuted_candidates=0,singleton_groups=0,permuted_groups=0)
    for bi in range(b):
        for pi in range(n):
            for li in range(l):
                for pattern in np.unique(bits[bi,:,pi,li]):
                    if not pattern:continue
                    send=np.flatnonzero(bits[bi,:,pi,li]==pattern);ix=send*l+li
                    counts["legal_candidates"]+=len(ix)
                    if len(ix)>1:
                        perm[bi,pi,ix]=np.roll(ix,1);counts["permuted_candidates"]+=len(ix);counts["permuted_groups"]+=1
                    else:counts["singleton_groups"]+=1
    ix=torch.as_tensor(perm,device=a["value"].device)
    # One bijection for all bands, exact lag/visibility/legality preservation.
    original=torch.arange(c*l,device=ix.device)[None,None].expand_as(ix)
    v=a["visibility"].permute(0,2,1,3,4).flatten(2,3)
    assert torch.equal(ix%l,original%l)
    assert torch.equal(v.gather(2,ix[...,None].expand_as(v)),v)
    assert torch.equal(a["legal"].gather(-1,ix),a["legal"])
    assert torch.equal(ix.sort(-1).values,original)
    z=a["value"].gather(-2,ix[:,:,None,:,None].expand_as(a["value"]))
    counts["actual_value_changed_candidates"]=int((z-a["value"]).abs().amax((2,4)).gt(1e-8).sum())
    return z,counts

def inspect(r,head,a,mask):
    q=a["q"];allow=a["allow"];attn=attention(a);count=allow.sum(-1).clamp_min(1)
    def centered(x):return (x-(x*allow).sum(-1,keepdim=True)/count[...,None])*allow
    total=centered(q@a["key"].mT/4)
    group={g:centered(q@k.mT/4) for g,k in a["kg"].items()}
    error=float((total-sum(group.values())).abs().max())
    d=delta(r,a);ds={g:delta(r,a,value=v) for g,v in a["vg"].items()}
    value_error=float((d-sum(ds.values())).abs().max())
    rows=[];cov=[];usage=[]
    changed_attn={g:attention(a,a["key"]-a["kg"][g]) for g in GROUPS}
    for scope in ("hidden_all_patches","hidden_endpoint_patch"):
        active=mask.permute(0,2,1)
        if scope=="hidden_endpoint_patch":active=active & (torch.arange(N,device=mask.device)==N-1)[None,:,None]
        w=a["weight"]*active[:,:,None,:];den=w.sum().clamp_min(1)
        queries=float(w.sum());recon_weight=active.permute(0,2,1)[...,None]
        def avg(x):return float((x*w).sum()/den)
        for g in (*GROUPS,"value_bias"):
            change=F.linear(ds[g],head.weight)
            full=F.linear(d,head.weight)
            rr=float((change.square()*recon_weight).sum()/(active.sum().clamp_min(1)*P))
            dot=float((change*full*recon_weight).sum()/(active.sum().clamp_min(1)*P))
            if g in group:
                x=group[g];shape=(*x.shape[:-1],mask.shape[1],len(LAGS))
                raw=(q@a["kg"][g].mT/4).reshape(shape);ok=allow.reshape(shape)
                within=(raw-(raw*ok).sum(-1,keepdim=True)/ok.sum(-1,keepdim=True).clamp_min(1))*ok
                m2=avg(x.square().sum(-1)/count)
                within_m2=avg(within.square().flatten(-2).sum(-1)/count)
                tv=avg((attn-changed_attn[g]).abs().sum(-1)/2)
            else:m2=within_m2=tv=0.
            rows.append(dict(scope=scope,group=g,queries=queries,logit_m2=m2,within_sender_logit_m2=within_m2,
                key_drop_attention_TV=tv,value_reconstruction_m2=rr,value_dot_full=dot))
        for g,x in group.items():
            for h,y in group.items():cov.append(dict(scope=scope,left=g,right=h,queries=queries,covariance=avg((x*y).sum(-1)/count)))
        mass=attn.reshape(*attn.shape[:-1],mask.shape[1],len(LAGS)).sum(-2)
        for li,lag in enumerate(LAGS):usage.append(dict(scope=scope,lag=lag,queries=queries,mass=avg(mass[...,li])))
    return rows,cov,usage,dict(logit_centering_error=error,value_linear_sum_error=value_error)

def panel_cases():
    src=Source()
    for domain,name in enumerate(("TEP","HAI")):
        rows=src.panel("select",domain,32)
        yield "source_"+name,src.windows(domain,[a for a,b in rows],[b for a,b in rows],"select"),dict(records=rows,source=True),None
    from ..native_fraction.receiver_probe import generate
    from ..native_fraction.operating_probe import regime
    for bank,first,platform_seed,length in (("archived_exposed",680001,721031,192),
                 ("fixed_same_process_warmup_discarded",2026120500,2026121500,384)):
        for lag in (4,8,16):
            for noise in (.04,.4):
                for edit in ("clean","propagated","delay","weak"):
                    records=[generate(first+i,lag,noise,edit,n=length) for i in range(8)]
                    yield f"{bank}/lag{lag}/noise{noise}/{edit}",np.stack([v[0][-192:] for v in records]),dict(bank=bank,lag=lag,noise=noise,edit=edit,source=False),np.asarray([v[2] for v in records])
        data,ids=regime(platform_seed,8)
        for edit,x in data.items():
            yield f"{bank}/platform/{edit}",x.cpu().numpy(),dict(bank=bank,lag=8,noise=.1,edit=edit,source=False),ids.cpu().numpy()

@torch.inference_mode()
def panels(mode,batch=4):
    dst=OUT/"panels"/mode
    if (dst/"receipt.json").exists():return
    start=time.perf_counter();m,source_embed=frozen(mode);before=state_hash(m)
    stats=[];covariance=[];usage=[];perms=[];scores=[];identities=[];errors=[]
    for case,data,meta,receiver in panel_cases():
        identities.append(dict(case=case,sha=hashlib.sha256(data.tobytes()).hexdigest(),count=len(data),**meta))
        for j in range(0,len(data),batch):
            x=torch.as_tensor(data[j:j+batch],device="cuda");acc={}
            for pair,mask in enumerate(evaluation_masks(x.shape[-1],x.device)):
                mask=mask[None].expand(len(x),-1,-1);pred=[{},{}]
                for view,vmask in enumerate((mask,~mask)):
                    patches=x.transpose(1,2).unflatten(-1,(N,P));masked=patches.masked_fill(vmask[...,None],0)
                    hidden=m.encoder(masked,output_hidden_states=False).last_hidden_state
                    a=parts(m.read,hidden,masked.flatten(-2),(~vmask)[...,None].expand(-1,-1,-1,P).flatten(-2))
                    s,c,u,e=inspect(m.read,m.head[1],a,vmask);tag=dict(mode=mode,case=case,pair=pair,view=view,batch_start=j)
                    stats.extend(dict(**tag,**v) for v in s);covariance.extend(dict(**tag,**v) for v in c);usage.extend(dict(**tag,**v) for v in u)
                    pv,pc=legal_permutation(a);perms.append(dict(**tag,**pc))
                    dd={"full":delta(m.read,a),"bypass":torch.zeros_like(hidden),
                        "old_roll":delta(m.read,a,value=a["value"].roll(1,-2)),"legal_permutation":delta(m.read,a,value=pv)}
                    for g in GROUPS:
                        for part in ("key","value","both"):
                            dd[f"drop_{g}_{part}"]=delta(m.read,a,
                                key=a["key"]-a["kg"][g] if part in ("key","both") else None,
                                value=a["value"]-a["vg"][g] if part in ("value","both") else None)
                    for v,d in dd.items():pred[view][v]=m.head(hidden+d)
                    if j==0 and pair==0:
                        direct=m.read(hidden,masked.flatten(-2),(~vmask)[...,None].expand(-1,-1,-1,P).flatten(-2))
                        e["direct_read_error"]=float((direct-dd["full"]).abs().max())
                        errors.append(dict(case=case,view=view,**e))
                for v in VARIANTS:
                    recon=torch.where(mask[...,None],pred[0][v],pred[1][v]);cc=components(m,x,recon,source_embed)
                    if v=="full":baseline_recon=recon
                    shift=(recon[:,:,-1]-baseline_recon[:,:,-1]).square().mean((1,2)).sqrt()
                    acc.setdefault((v,"prediction_last_patch_change_rms","system"),[]).append(shift)
                    for k,value in cc.items():
                        acc.setdefault((v,k,"system"),[]).append(value.mean(1))
                        if receiver is not None:
                            ids=torch.as_tensor(receiver[j:j+len(x)],device="cuda")
                            acc.setdefault((v,k,"known_receiver_diagnostic"),[]).append(value[torch.arange(len(x),device="cuda"),ids])
                    if j==0 and pair==0 and v=="full":
                        exact=m(x,mask,loss=False)
                        assert float((exact["reconstruction"]-recon).abs().max())<1e-5
                del pred
            for (variant,component,unit),seq in acc.items():
                z=torch.stack(seq).mean(0).cpu().numpy()
                scores.extend(dict(mode=mode,case=case,index=j+i,variant=variant,component=component,unit=unit,score=float(v)) for i,v in enumerate(z))
        print(json.dumps(dict(mode=mode,case=case,seconds=time.perf_counter()-start)),flush=True)
    assert before==state_hash(m)
    assert max(v["direct_read_error"] for v in errors)<1e-5
    assert max(v["value_linear_sum_error"] for v in errors)<1e-5
    dst.mkdir(parents=True,exist_ok=True)
    for name,rows in (("groups",stats),("covariance",covariance),("lag_usage",usage),("permutations",perms),("scores",scores)):
        pd.DataFrame(rows).to_csv(dst/(name+".csv"),index=False)
    write(dst/"receipt.json",dict(mode=mode,checkpoint=digest(checkpoint(mode)),
        source_embedding_checkpoint=digest(checkpoint("Z")),inputs=identities,numerical_checks=errors,
        state_unchanged=True,all_parameters_frozen=True,seconds=time.perf_counter()-start,
        known_identity_used_in_deployment=False,code=digest(__file__)))

def main():
    p=argparse.ArgumentParser();p.add_argument("command",choices=["query","panels","run","collect"])
    p.add_argument("--mode",choices=["Z","N","U"],default="Z");p.add_argument("--batch",type=int)
    a=p.parse_args();torch.set_num_threads(1)
    if a.command=="run":query(a.mode,64);panels(a.mode,4)
    elif a.command=="query":query(a.mode,a.batch or 64)
    elif a.command=="panels":panels(a.mode,a.batch or 4)
    else:
        from .attribution_analysis import collect
        collect()

if __name__=="__main__":main()
