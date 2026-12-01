"""Read two trained native decoders from the exact same frozen native encoding."""
import fcntl
import time
import numpy as np
import torch

from .native_v_conditioning import sha
from .timeradar_history_experiment import model
from .timeradar_history_context import record_window
from .timeradar_history_paper import read,scoring_input
from .timeradar_history_smd import array_hash
from .trajectory_experiment import dump


@torch.no_grad()
def score_pair(w,out,domain,part,parts):
    directories={mode:out/"native_readout"/mode/"scores/F"/domain/"native" for mode in ("U","F")}
    for path in directories.values():
        path.mkdir(parents=True,exist_ok=True)
    with (directories["U"]/f"{part}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        paths={m:p/f"{part}.npz" for m,p in directories.items()}
        parents={m:out/domain/key/"selected.pt" for m,key in
                 (("U","native"),("F","F_native_full_normal_block"))}
        stamps={m:read(p.with_name("receipt.json"))["sha256"] for m,p in parents.items()}
        if all(p.with_suffix(".json").exists() for p in paths.values()):
            for m,p in paths.items():
                r=read(p.with_suffix(".json"))
                assert r["checkpoint_sha256"]==stamps[m] and r["score_sha256"]==sha(p) and r["parts"]==parts
            return
        tick=time.monotonic()
        networks={}
        for m,p in parents.items():
            assert sha(p)==stamps[m]
            networks[m]=model(w,"native")
            networks[m].load_state_dict(torch.load(p,map_location="cpu",weights_only=True)["model"])
        for k,v in networks["U"].native.state_dict().items():
            if not k.startswith("decoder."):
                assert torch.equal(v,networks["F"].native.state_dict()[k])
        x,origin,(lo,hi)=scoring_input(w,domain,"F")
        fingerprint=array_hash(x)
        values=torch.as_tensor(x,device="cuda")
        ix=np.arange(lo+(hi-lo)*part//parts,lo+(hi-lo)*(part+1)//parts)
        a,b=networks["U"],networks["F"]
        ifrft=a.native.forward.__func__.__globals__["ifrft"]
        order=[]
        hook=a.native.net.register_forward_hook(lambda module,args,out: order.append(out))
        scores=[]
        max_error=0.
        try:
            for i,t in enumerate(ix):
                win=record_window(values,int(t)-origin-99,(0,len(values)),512)
                h,cur,meta=win
                order.clear()
                rep,copies=a(h,cur,**meta,bypass=True)
                assert len(order)==1
                decoded=b.native.decoder(rep)
                second=ifrft(decoded,order[0].reshape(()),dim=-1).abs()
                second=second.reshape(10,1,x.shape[-1],100).transpose(-1,-2)
                if i in (0,len(ix)-1):
                    standalone=b(h,cur,**meta,bypass=True)[1]
                    torch.testing.assert_close(second,standalone,rtol=2e-5,atol=2e-6)
                    max_error=max(max_error,float((second-standalone).abs().max()))
                scores.append(torch.stack([v.var(0,correction=1).mean(-1)[0,-1] for v in (copies,second)]))
        finally:
            hook.remove()
        array=torch.stack(scores).cpu().numpy().astype(np.float64)
        assert np.isfinite(array).all()
        elapsed=time.monotonic()-tick
        for i,(mode,path) in enumerate(paths.items()):
            np.savez_compressed(path,index=ix,score=array[:,i],available=ix,current_start=ix-99,history_start=ix-611)
            dump(path.with_suffix(".json"),dict(part=part,parts=parts,points=len(ix),start=int(ix[0]),stop=int(ix[-1])+1,
                 checkpoint_sha256=stamps[mode],score_sha256=sha(path),numeric_input_sha256=fingerprint,
                 target_mode=mode,source_fold="tep_hai",labels_read=False,shared_encoder_with=["U","F"],
                 joint_process_seconds=elapsed,peak_bytes=torch.cuda.max_memory_allocated(),
                 F_standalone_copy_max_error=max_error))
