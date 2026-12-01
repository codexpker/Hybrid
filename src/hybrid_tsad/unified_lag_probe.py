"""Independent known-delay simulations. All edits use a fixed last-block support."""
import time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .timeradar_history_experiment import model
from .timeradar_history_context import record_window
from .native_v_conditioning import sha
from .timeradar_history_paper import read
from .trajectory_evaluation import save_rows
from .trajectory_experiment import dump
from .unified_lag import score, LAGS
from .unified_lag_features import restore
from .unified_lag_source import source_data
from .timeradar_history_experiment import get_source


def check_paths(w,out,net,scale):
    groups=source_data(w)["select"]
    with np.load(out/"plans.npz") as p:
        draws=p["select"][:4]
    checks=[]
    for i,r in enumerate(draws):
        h,x,meta=get_source(groups,r,"cuda")
        hp,xp,mp=get_source(groups,draws[(i+1)%len(draws)],"cuda")
        rng=torch.cuda.get_rng_state()
        _,raw,_=net(h,x,**meta)
        net(hp,xp,**mp)
        again=net(h,x,**meta)[1]
        torch.testing.assert_close(raw,again,atol=2e-6,rtol=2e-5)
        assert torch.equal(rng,torch.cuda.get_rng_state())
        with torch.enable_grad():
            _,raw,_=net(h,x,**meta)
            s=score(torch.log1p(raw/scale),torch.zeros_like(scale[1:]))
            names=("history.patch.weight","filter_slope.weight","order_offset.weight","native.decoder.w1")
            params=dict(net.named_parameters())
            grads=torch.autograd.grad(s,[params[k] for k in names])
            checks.append(dict(channels=x.shape[-1],draw=r.tolist(),norms={
                k:float(g.norm()) for k,g in zip(names,grads,strict=True)}))
    assert all(any(row["norms"][k]>0 for row in checks) for k in names)
    dump(out/"probe/path_check.json",dict(legal_records=True,fixed_rng=True,
         sequential_window_independence=True,rtol=2e-5,atol=2e-6,checks=checks))


def generate(width, seed, delay=4):
    rng=np.random.default_rng(seed)
    drivers=rng.normal(size=(740,width//2))
    for t in range(1,len(drivers)):
        drivers[t]=.78*drivers[t-1]+np.sqrt(1-.78**2)*drivers[t]
    x=np.zeros((740,width))
    n=width//2
    x[:,:n]=drivers
    x[delay:,n:2*n]=drivers[:-delay]
    x[:delay,n:2*n]=drivers[:delay]
    x[:,n:2*n]+=.04*rng.normal(size=(740,n))
    if width%2:
        x[:,-1]=drivers.mean(1)
    x=x[-612:].copy()
    expected=x[:-delay,0]
    observed=x[delay:,n]
    assert np.sqrt(np.mean((expected-observed)**2))<.06
    env=np.zeros(612)
    env[-24:]=np.sin(np.linspace(0,np.pi,24))**2
    lag=x[np.maximum(0,np.arange(612)-delay)]-x
    common=env[:,None]*lag
    relative=np.zeros_like(x)
    relative[:,n:2*n]=common[:,n:2*n]
    # Shift all variables in the control, with overall edit energy fixed.
    control=common*(np.linalg.norm(relative)/np.linalg.norm(common))
    alternating=np.where(np.arange(612)%2,1.,-1.)
    self_delta=np.zeros_like(x)
    self_delta[:,0]=.25*env*alternating
    smooth=np.zeros_like(x)
    smooth[:,0]=env*np.linalg.norm(self_delta)/np.linalg.norm(env)
    weak=np.zeros_like(x)
    weak[:,0]=.10*env
    weak_common=np.broadcast_to(.10*env[:,None]/np.sqrt(width),x.shape)
    for a,b in ((relative,control),(self_delta,smooth),(weak,weak_common)):
        np.testing.assert_allclose((a*a).sum(),(b*b).sum())
    variants={"clean":x,"common_shift":x+common,"cross_shift":x+relative,
        "energy_common":x+control,"self_alternation":x+self_delta,
        "energy_smooth":x+smooth,"weak_pulse":x+weak,"weak_common":x+weak_common}
    for v in variants.values():
        np.testing.assert_array_equal(v[:-24],x[:-24])
    return variants


@torch.no_grad()
def run(w,out):
    tic=time.monotonic()
    net,parent=restore(w,out,"unified")
    init,_=restore(w,out,"initial")
    native=model(w,"native")
    ck=out/"source/native/selected.pt"
    assert sha(ck)==read(out/"binding.json")["native_source"]
    native.load_state_dict(torch.load(ck,map_location="cpu",weights_only=True)["model"])
    scale=torch.tensor(read(out/"source/unified/scale.json")["scale"],device="cuda")
    (out/"probe").mkdir(exist_ok=True)
    check_paths(w,out,net,scale)
    rows=[]
    for width in (25,31):
        for i in range(32):
            seed=910020+width*100+i
            for variant,x in generate(width,seed).items():
                h,c,meta=record_window(torch.tensor(x,dtype=torch.float32,device="cuda"),512,(0,612),512)
                for key,m in (("unified",net),("initial",init),("native",native)):
                    if key=="native":
                        value=float(m(h,c,**meta,bypass=True)[1].var(0,correction=1).mean(-1)[0,-1])
                        row={}
                    else:
                        copies,r,alpha=m(h,c,**meta)
                        z=torch.log1p(r/scale)
                        value=float(score(z,torch.zeros_like(z[1:])))
                        row=dict(order=float(alpha),v=float(r[0]),**{
                            f"{group}{lag}":float(r[1+2*j+k]) for j,lag in enumerate(LAGS)
                            for k,group in enumerate(("self","cross"))})
                    rows.append(dict(width=width,seed=seed,variant=variant,model=key,score=value,**row))
    dest=out/"probe"
    dest.mkdir(exist_ok=True)
    summaries=[]
    for width in (25,31):
        for key in ("unified","initial","native"):
            s={a:np.asarray([r["score"] for r in rows if r["width"]==width and r["model"]==key and r["variant"]==a])
               for a in {r["variant"] for r in rows}}
            for a,b in [(v,"clean") for v in sorted(s) if v!="clean"]+[
                        ("cross_shift","energy_common"),("self_alternation","energy_smooth"),
                        ("weak_pulse","weak_common")]:
                diff=s[a]-s[b]
                auc=roc_auc_score(np.r_[np.ones(32),np.zeros(32)],np.r_[s[a],s[b]])
                summaries.append(dict(width=width,model=key,positive=a,reference=b,n=32,
                                      AUC=auc,mean_difference=diff.mean(),wins=int(sum(diff>0))))
    save_rows(dest/"points.csv",rows)
    save_rows(dest/"summary.csv",summaries)
    dump(dest/"receipt.json",dict(parent=parent,step="sealed Z",independent_seeds=True,
        known_follower_delay=4,edit_support=[588,612],matched_l2=True,
        seconds=time.monotonic()-tic,peak_bytes=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    import sys
    torch.set_num_threads(1)
    run(*(Path(a).resolve() for a in sys.argv[1:]))
