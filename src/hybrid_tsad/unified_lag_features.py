"""Extract every needed seven-coordinate endpoint once per source state."""
import argparse
import time
from pathlib import Path
import numpy as np
import torch

from .native_v_conditioning import sha
from .timeradar_history_context import record_window
from .timeradar_history_experiment import get_source
from .timeradar_history_paper import scoring_input, FROZEN, read
from .timeradar_history_smd import array_hash
from .trajectory_experiment import ROLES, dump, target
from .left_multisource import target_inputs
from .unified_lag import make_model
from .unified_lag_source import source_data


def restore(w,out,arm):
    revised=read(out/"binding.json").get("cross_selection")=="past_strength_stability"
    net=make_model(w,history_edges=revised)
    if arm=="initial":
        return net,"official-initial-seed2025"
    receipt=read(out/"source/unified/receipt.json")
    path=out/"source/unified/selected.pt"
    assert sha(path)==receipt["sha256"]
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"])
    return net,receipt["sha256"]


def target_windows(w,domain,arm):
    x,origin,public=scoring_input(w,domain,"public")
    q,qo,query=scoring_input(w,domain,"F")
    assert array_hash(q)==array_hash(x[qo-origin:qo-origin+len(q)])
    assert query[0]-611>=qo
    rr=w/FROZEN/domain/"F_support_full_normal_block"
    with np.load(rr/"inputs.npz") as z:
        ends=z["ends"]+ROLES[domain]["U"][0]
        for endpoint,footprint in zip(ends,z["footprints"],strict=True):
            np.testing.assert_allclose(x[endpoint-origin-611:endpoint-origin+1],footprint,rtol=2e-6,atol=2e-6)
    _,_,sc,_=target_inputs(w,domain)
    u=sc.transform(target(w,domain,"U")).astype(np.float32)
    offset=ROLES[domain]["U"][0]-origin
    np.testing.assert_array_equal(x[offset:offset+len(u)],u)
    keys=(np.arange(*public) if arm=="unified" else np.union1d(ends,np.arange(*query)))
    assert keys.min()>=public[0] and keys.max()<public[1]
    return x,origin,keys,public,query


@torch.no_grad()
def extract(w,out,arm,role,part,parts):
    tic=time.monotonic()
    dest=out/"features"/arm/role
    dest.mkdir(exist_ok=True,parents=True)
    path=dest/f"{part}.npz"
    if role in ("scale","replay"):
        with np.load(out/"plans.npz") as p:
            keys=p["source"][:2].reshape(-1,3) if role=="scale" else np.unique(p["replay"].reshape(-1,3),axis=0)
        records=source_data(w)["fit"]
        def window(k):
            return get_source(records,k,"cuda")
        input_id=read(out/"binding.json")["source_contract"]
    else:
        x,o,keys,public,query=target_windows(w,role,arm)
        input_id=array_hash(x)
        x=torch.as_tensor(x,device="cuda")
        def window(k):
            return record_window(x,int(k)-o-99,(0,len(x)),512)
    net,parent=restore(w,out,arm)
    ix=keys[len(keys)*part//parts:len(keys)*(part+1)//parts]
    if path.with_suffix(".json").exists():
        meta=read(path.with_suffix(".json"))
        assert meta["parent"]==parent and meta["input_id"]==input_id and meta["sha256"]==sha(path)
        assert meta["keys_sha256"]==array_hash(ix)
        return
    samples=[]
    for k in ix:
        h,x0,meta=window(k)
        samples.append(net(h,x0,**meta)[1])
    features=torch.stack(samples).cpu().numpy()
    assert features.shape==(len(ix),7) and np.isfinite(features).all()
    h,x0,meta=window(ix[0])
    repeat=net(h,x0,**meta)[1].cpu().numpy()
    np.testing.assert_allclose(repeat,features[0],rtol=2e-5,atol=2e-6)
    np.savez_compressed(path,keys=ix,features=features)
    dump(path.with_suffix(".json"),dict(parent=parent,input_id=input_id,part=part,parts=parts,
        points=len(ix),keys_sha256=array_hash(ix),sha256=sha(path),seconds=time.monotonic()-tic,
        first_repeat_max=float(np.max(abs(repeat-features[0]))),peak_bytes=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    import sys
    torch.set_num_threads(1)
    w,out,arm,role,part,parts=sys.argv[1:]
    extract(Path(w).resolve(),Path(out).resolve(),arm,role,int(part),int(parts))
