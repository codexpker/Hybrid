"""Label-free feature and mechanism diagnostics for the range experiment."""

import time

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch.nn import functional as F

from . import mechanism
from .data import Source, Target, digest, gather, write
from .engine import load
from .model import evaluation_masks
from .range_restoration import CORE, ROOT, RUN, SEED, TARGETS, job_name


def open_eval(path):
    model, _ = load(path)
    return model.eval()


@torch.inference_mode()
def stats(model, batches, reference=None):
    """Time/prediction diagnostics on known-normal panels, all reduced within a view."""
    rows = []
    for x in batches:
        m = evaluation_masks(x.shape[-1], x.device)[0][None].expand(len(x), -1, -1)
        out = model(x, m, details=model.read is not None)
        pred = out["reconstruction"]
        row = dict(L0=float(out["loss"]), mse=float(out["mse"]), patch=float(out["contrast"]),
                   score=float(out["score"].mean()), prediction_rms=float(pred.square().mean()))
        if model.read is not None:
            vectors = {key: torch.cat([v[key].reshape(-1, v[key].shape[-1]) for v in out["views"]])
                       for key in ("encoded", "delta", "head_input")}
            e, r, h = (vectors[key] for key in ("encoded", "delta", "head_input"))
            v = e + r
            for key, vec in (("e", e), ("r", r), ("v", v), ("h", h)):
                row[key+"_norm"] = float(vec.norm(dim=-1).mean())
                row[key+"_norm_p99"] = float(torch.quantile(vec.norm(dim=-1), .99))
            row["cos_h_e"] = float(F.cosine_similarity(h, e, dim=-1).mean())
            row["head_norm_excess"] = float((h.square().sum(-1)-e.square().sum(-1)).max())
        if reference is not None:
            original = reference(x, m, details=reference.read is not None)
            row["prediction_rms_from_Z"] = float((pred-original["reconstruction"]).square().mean())
            row["score_shift_from_Z"] = float((out["score"]-original["score"]).mean())
            if model.read is not None and reference.read is not None:
                lhs = torch.cat([v["head_input"] for v in out["views"]])
                rhs = torch.cat([v["head_input"] for v in original["views"]])
                row["cos_h_Z"] = float(F.cosine_similarity(lhs, rhs, dim=-1).mean())
        rows.append((len(x),row))
    weights = [n for n,_ in rows]
    result = {key: float(np.average([row[key] for _,row in rows],weights=weights))
              if key!="head_norm_excess" else max(row[key] for _,row in rows) for key in rows[0][1]}
    for key in ("prediction_rms","prediction_rms_from_Z"):
        if key in result:
            result[key] = result[key] ** .5
    norms=model.head[-1].weight.norm(dim=-1)
    return dict(windows=sum(weights),head_row_norms=norms.cpu().tolist(),
                head_row_norm_mean=float(norms.mean()),head_row_norm_max=float(norms.max()),**result)


def known_panel(target):
    _, select = target.normal()
    ends = np.linspace(191,len(select)-1,256).astype("int64")
    return [gather(select,ends[i:i+4]) for i in range(0,len(ends),4)]


@torch.inference_mode()
def permuted_evidence(model):
    from .model import evaluation_masks

    def pair(x):
        measurements = {}
        counts = {}
        for intervention in (False,True):
            scores = []
            for mask in evaluation_masks(x.shape[-1],x.device):
                out = model(x,mask[None].expand(len(x),-1,-1),loss=False,details=intervention,
                            permute_legal_value=intervention)
                scores.append(out["score"])
                if intervention:
                    for view in out["views"]:
                        for key,val in view["permutation_counts"].items():
                            counts[key] = counts.get(key,0)+val
            measurements[intervention] = torch.stack(scores).mean(0).cpu().numpy()
        return measurements[False],measurements[True],counts

    rows=[]
    query_probes={}
    source=Source()
    for domain in (0,1):
        members=source.panel("select",domain,count=8)
        for index in range(0,len(members),4):
            members_batch=members[index:index+4]
            x=torch.as_tensor(source.windows(domain,*zip(*members_batch),"select"),device="cuda")
            full, perm, counts=pair(x)
            rows.append(dict(panel=("TEP","HAI")[domain]+"_normal_SELECT",count=len(full),
                             mean_absolute_score_shift=float(np.abs(perm-full).mean()),**counts))
    for lag in (4,8,16):
        for noise in (.04,.4):
            views={}
            for edit in ("clean","propagated","delay","weak"):
                samples=[mechanism.generate(680001+i,lag,noise,edit,n=192)[0][-192:] for i in range(16)]
                views[edit]=pair(torch.as_tensor(np.stack(samples),device="cuda"))
            for positive,negative in (("delay","propagated"),("weak","clean"),("propagated","clean")):
                def auc(k):
                    a,b=views[positive][k],views[negative][k]
                    return float(roc_auc_score(np.r_[np.ones(len(a)),np.zeros(len(b))],np.r_[a,b]))
                rows.append(dict(panel="fixed_archived_subset",lag=lag,noise=noise,count=16,
                                 comparison=positive+"-"+negative,system_auc=auc(0),permuted_auc=auc(1),
                                 **{key:views[positive][2][key]+views[negative][2][key]
                                    for key in views[positive][2]}))
    for name in TARGETS:
        target=Target(name)
        lo,hi=target.panels["query"]
        ends=np.linspace(lo,hi-1,128).astype("int64")
        examples=[pair(target.get(ends[i:i+8])) for i in range(0,len(ends),8)]
        query_probes[name+"_ends"]=ends
        query_probes[name+"_full"]=np.concatenate([row[0] for row in examples])
        query_probes[name+"_permuted"]=np.concatenate([row[1] for row in examples])
        totals={key:sum(row[2][key] for row in examples) for key in examples[0][2]}
        rows.append(dict(panel=name+"_fixed_query_numeric",count=len(ends),
                         mean_absolute_score_shift=float(np.abs(query_probes[name+"_full"]-
                                                              query_probes[name+"_permuted"]).mean()),**totals))
    return rows,query_probes


@torch.inference_mode()
def frozen_interface():
    from .context_repair_run import weights
    from .target_components import checkpoint as component_checkpoint
    target=Target("SWAT")
    batches=known_panel(target)
    paths={"raw_Z":weights("raw"),"rec_only_N":component_checkpoint("SWAT_N","10",2000),
           "rec_only_U":component_checkpoint("SWAT_U","10",2000)}
    lo,hi=target.panels["query"]
    ends=np.linspace(lo,hi-1,1024).astype("int64")
    rows=[]
    bank={"ends":ends}
    for label,path in paths.items():
        model=open_eval(path)
        assert model.arm=="full" and not model.restore_range
        for enabled in (False,True):
            model.restore_range=enabled
            rows.append(dict(endpoint=label,head_interface="restored" if enabled else "additive",
                             checkpoint=digest(path),panel="known_normal_SELECT",
                             **stats(model,batches)))
            # Same fixed percentile-spaced endpoints, five original masks.
            # No label informs the panel or any training decision.
            bank[label+("_restored" if enabled else "_additive")]=np.concatenate([
                model.score(target.get(ends[i:i+64])).cpu().numpy() for i in range(0,len(ends),64)])
    return rows,bank


def diagnose(arm,mode,task):
    start=time.perf_counter()
    folder=ROOT/"diagnostics"/job_name(("diagnose",arm,mode,task))
    folder.mkdir(parents=True,exist_ok=True)
    if mode=="interface":
        rows,bank=frozen_interface()
        np.savez_compressed(folder/"interface_scores.npz",**bank)
        write(folder/"receipt.json",dict(geometry=rows,bank=digest(folder/"interface_scores.npz"),
                                         target_labels_read=False,seconds=time.perf_counter()-start))
        return
    cp=RUN.checkpoint(arm,mode,task)
    mechanism.run(SEED,arm,mode,task,checkpoint=cp,output=folder/"mechanism")
    geometry=[]
    permutations=[]
    permutation_bank=None
    if arm in CORE and mode in ("Z","U","N","S"):
        m=open_eval(cp)
        z=open_eval(RUN.checkpoint(arm,"Z")) if mode!="Z" else None
        for name in (TARGETS if task is None else (task,)):
            geometry.append(dict(arm=arm,mode=mode,task=name,panel="known_normal_SELECT",
                                 **stats(m,known_panel(Target(name)),z)))
        if arm=="C" and mode=="Z":
            permutations,probes=permuted_evidence(m)
            permutation_file=folder/"permutation_query.npz"
            np.savez_compressed(permutation_file,**probes)
            permutation_bank=digest(permutation_file)
    write(folder/"receipt.json",dict(checkpoint=digest(cp),arm=arm,mode=mode,task=task,
             geometry=geometry,permutations=permutations,permutation_bank=permutation_bank,target_labels_read=False,
             seconds=time.perf_counter()-start))
