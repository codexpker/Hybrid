"""Geometry, mechanisms and the post-seal evaluation of range restoration."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch
from torch.nn import functional as F

from . import mechanism
from .data import Source, Target, digest, gather, write
from .engine import load
from .model import evaluation_masks
from .range_restoration import ARMS, CORE, ROOT, RUN, SEED, TARGETS, WARM_SHA, job_name, jobs, read
from .retained_results import METRICS, table
from .target_component_results import intervals

DOCS = Path("docs/experiments/lag_masked/range_restoration")
EXTERNAL = DOCS.parent / "external_comparison"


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


def score_metrics(pair):
    from ..native_fraction.measure import labels
    from .external_common_axis import subset_metrics
    path, axes, common = pair
    receipt=read(path/"receipt.json")
    score_file=path/"scores.npz"
    assert digest(score_file)==receipt["bank"]
    mode=path.name
    arm=path.parent.parent.name
    task=receipt["task"]
    y=labels(task)
    measurements=[]
    with np.load(score_file) as z:
        for panel,(a,b) in receipt["input"]["panels"].items():
            limits=axes[(task,panel)]
            assert (a,b,int(y[a:b].sum()))==limits
            values=z[f"{mode}_{panel}"]
            ix=np.arange(a,b)
            roles=[("original",a,b)]
            if (task,panel) in common:
                c,d=common[(task,panel)]
                roles.append(("CATCH_common",c,d))
            computed={}
            for axis,lo,hi in roles:
                bounds=(lo,hi)
                if bounds not in computed:
                    computed[bounds]=subset_metrics(ix,values,y,lo,hi)
                measurements.append(dict(task=task,arm=arm,mode=mode,panel=panel,axis=axis,
                                         start=lo,stop=hi,seed=SEED,checkpoint=receipt["parent"],
                                         bank=receipt["bank"],**computed[bounds]))
    return measurements


def event_diagnostics(paths):
    from scipy.stats import rankdata
    from ..native_fraction.measure import labels

    rows=[]
    new_scores={}
    for path in paths:
        arm,task,mode=path.parent.parent.name,path.parent.name,path.name
        if arm not in CORE or task not in TARGETS or mode not in ("Z","U","N","S"):
            continue
        receipt=read(path/"receipt.json")
        a,b=receipt["input"]["panels"]["query"]
        with np.load(path/"scores.npz") as z:
            new_scores[arm,task,mode]=z[mode+"_query"]
        y=labels(task)>0
        event=y[a:b]
        prefix=np.r_[0,np.cumsum(y)]
        ends=np.arange(a,b)
        fully_normal=prefix[ends+1]==prefix[ends-191]
        scores=new_scores[arm,task,mode]
        rank=rankdata(scores)/len(scores)
        groups={"event":event,"normal_F192":fully_normal,
                "normal_end_footprint_overlaps_event":~event&~fully_normal}
        for index,(lo,hi) in enumerate(intervals(y)):
            if lo<b and hi>a:
                group=np.zeros(len(event),dtype=bool)
                group[max(a,lo)-a:min(b,hi)-a]=True
                groups[f"event_{index}_{lo}_{hi}"]=group
        for group,mask in groups.items():
            if mask.any():
                rows.append(dict(arm=arm,task=task,mode=mode,group=group,points=int(mask.sum()),
                                 score_mean=float(scores[mask].mean()),score_p99=float(np.quantile(scores[mask],.99)),
                                 mean_rank=float(rank[mask].mean())))
    return rows


def train_rights(mode):
    return {"Z":"Normal TEP+HAI source; existing target preprocessing", "S":"Source-only continuation",
            "U":"Mixed U-FIT plus normal source replay", "N":"Known normal FIT plus normal source replay",
            "F":"Fixed event and normal support plus normal source replay",
            "normal_support":"Normal support plus normal source replay",
            "scratch_F":"Random network, fixed event and normal support, normal source replay"}[mode]


def collect(axis_path,common_path,wait):
    listed=tuple(jobs(True))
    queue=ROOT/"queue"
    if wait:
        while not all(output.exists() and (queue/(job_name(job)+".run.json")).exists()
                      for job,output,_ in listed):
            failures=[p.name for p in queue.glob("*.failed.json")]
            if failures:
                raise RuntimeError(f"Resolve queue failures before opening labels: {failures}")
            time.sleep(20)
    for job,output,_ in listed:
        assert output.exists() and read(queue/(job_name(job)+".run.json"))["returncode"]==0
    timing=[read(queue/(job_name(job)+".run.json")) for job,_,_ in listed]
    details={}
    geometry,permutations,frozen,mechanisms,curves=[],[],[],[],[]
    paths=[]
    for (kind,arm,mode,task),artifact,_ in listed:
        meta=read(artifact)
        if kind=="score":
            assert meta["parent"]==digest(RUN.checkpoint(arm,mode,task))
            assert meta["seed"]==SEED and meta["window"]==192 and meta["mask_pairs"]==5
            paths.append(artifact.parent)
        elif kind=="fit":
            assert meta["seed"]==SEED and meta["steps"]==(4000 if mode=="source" else
                240 if mode in ("F","normal_support","scratch_F") else 2000)
            if mode=="source":
                assert digest(Path(meta["parent"]))==WARM_SHA
                assert digest(RUN.checkpoint(arm,"Z"))==meta["selected_sha"]
                curves.extend(dict(arm=arm,**x) for x in read(artifact.parent/"curve.json"))
            else:
                assert not meta["target_labels_read"] and meta["reference_z"]==digest(RUN.checkpoint(arm,"Z"))
                assert meta["checkpoint"]==digest(RUN.checkpoint(arm,mode,task))
        elif mode=="interface":
            frozen.extend(meta["geometry"])
            assert meta["bank"]==digest(artifact.parent/"interface_scores.npz")
            with np.load(artifact.parent/"interface_scores.npz") as z:
                for row in frozen:
                    base=z[row["endpoint"]+"_additive"]
                    edit=z[row["endpoint"]+"_restored"]
                    row["query_probe_mean_score_shift"]=float((edit-base).mean())
                    row["query_probe_abs_score_shift"]=float(np.abs(edit-base).mean())
        else:
            geometry.extend(meta["geometry"])
            permutations.extend(meta["permutations"])
            mechanism_path=artifact.parent/"mechanism"
            witness=read(mechanism_path/"receipt.json")
            assert witness["checkpoint"]==meta["checkpoint"]==digest(RUN.checkpoint(arm,mode,task))
            assert digest(mechanism_path/"scores.npz")==witness["scores"]
            m=pd.read_csv(mechanism_path/"metrics.csv",float_precision="round_trip")
            mechanisms.append(m.assign(arm=arm,mode=mode,task=task or "shared"))
        details[job_name((kind,arm,mode,task))]=meta

    axis_frame=pd.read_csv(axis_path)
    axes={(r.task,r.panel):(r.start,r.stop,r.positives) for r in axis_frame.itertuples()}
    common_frame=pd.read_csv(common_path)
    common={(r.task,r.panel):(r.common_start,r.common_stop) for r in common_frame.itertuples()}
    with ProcessPoolExecutor(max_workers=8) as pool:
        metrics=[row for rows in pool.map(score_metrics,[(p,axes,common) for p in paths]) for row in rows]
    from ..native_fraction.measure import labels
    from sklearn.metrics import average_precision_score
    perm=ROOT/"diagnostics/diagnose_C_Z/permutation_query.npz"
    assert digest(perm)==details["diagnose_C_Z"]["permutation_bank"]
    with np.load(perm) as z:
        for name in TARGETS:
            selection=labels(name)[z[name+"_ends"]]
            positive=int(selection.sum())
            assert 0<positive<len(selection)
            for intervention in ("full","permuted"):
                score=z[name+"_"+intervention]
                permutations.append(dict(panel=name+"_fixed_query_labels_postseal",
                    intervention=intervention,count=len(score),positives=positive,
                    AP=float(average_precision_score(selection,score)),ROC_AUC=float(roc_auc_score(selection,score))))
    df=pd.DataFrame(metrics)
    df["domain"]=df.task.where(~df.task.str.startswith("machine-"),"SMD")
    df["training"]=df["mode"].map(train_rights)
    out=ROOT/"published"
    out.mkdir(exist_ok=True)
    for name,frame in (("entity",df),("mechanism",pd.concat(mechanisms,ignore_index=True)),
                       ("event_and_tail",pd.DataFrame(event_diagnostics(paths))),
                       ("source_learning",pd.DataFrame(curves)),("geometry",pd.DataFrame(geometry)),
                       ("legal_permutation",pd.DataFrame(permutations)),("frozen_interface",pd.DataFrame(frozen)),
                       ("timing",pd.DataFrame(timing).drop(columns="pid"))):
        frame.to_csv(out/(name+".csv"),index=False)
    write(out/"identity.json",dict(preflight=read(ROOT/"preflight.json"),jobs=details,
                                   axes=digest(axis_path),common_axes=digest(common_path)))


def publish(source, external, output):
    data=pd.read_csv(source/"entity.csv",float_precision="round_trip")
    output.mkdir(parents=True,exist_ok=True)
    source_rows=data[(data.panel=="public")&(data["mode"]=="Z")]
    names=dict(A="A Complete MMA (eval training)",B="B Additive read (eval training)",
               C="C Range-restored read",D="D Range, time",E="E Range, Fourier",
               F="F Range, own variable",G="G Range, zero lag")
    for axis in ("original","CATCH_common"):
        grouped=source_rows[source_rows.axis.eq(axis)].groupby(["domain","arm","training"],as_index=False)
        new=grouped[METRICS].mean()
        new["entities"]=grouped.size()["size"]
        assert new.loc[new.domain.eq("SMD"),"entities"].eq(28).all()
        new["model"]=new.arm.map(names)
        new["training_seeds"]=1
        new["mode"]="Z"
        new["context"]="W192/P16, common_channel, five masks"
        new["availability"]="Window endpoint"
        refs=external if axis=="original" else external/"catch_common"
        prefix="" if axis=="original" else "common_"
        frozen=pd.read_csv(refs/(prefix+"public_frozen.csv"),float_precision="round_trip")
        normal=pd.read_csv(refs/(prefix+"public_normal.csv"),float_precision="round_trip")
        columns=["domain","model","mode","training","training_seeds","entities","context","availability",
                 *[name for m in METRICS for name in (m,m+"_sd")]]
        table(output,"table1_"+axis,pd.concat([new,frozen,normal],ignore_index=True).reindex(columns=columns))
    q=data[data.axis.eq("original")&data.panel.eq("query")&data.task.isin(TARGETS)&data.arm.isin(CORE)]
    table(output,"table2_query",q[["task","arm","mode","training","start","stop","positives",*METRICS]])
    pairs=[]
    def paired(group,left,right,label):
        both=group.set_index(["arm","mode"])
        if left in both.index and right in both.index:
            pairs.append(dict(task=group.task.iloc[0],left="/".join(left),right="/".join(right),
                              contrast=label,**{m:both.loc[left,m]-both.loc[right,m] for m in METRICS}))
    for _,g in q.groupby("task"):
        for arm in CORE:
            for left,right in (("U","Z"),("U","S"),("N","Z"),("N","S"),("F","normal_support")):
                paired(g,(arm,left),(arm,right),left+" minus "+right)
        paired(g,("C","F"),("C","scratch_F"),"Source initialization")
        for mode in ("Z","S","U","N","F","normal_support"):
            for left,right in (("C","B"),("C","A")):
                paired(g,(left,mode),(right,mode),"Architecture at same training permission")
    table(output,"table2_pairs",pairs)
    m=pd.read_csv(source/"mechanism.csv",float_precision="round_trip")
    m["scenario"]=np.where(m.noise.eq(.1),"platform","short_response")
    table(output,"table3_system",m[m.unit.eq("system")].groupby(
        ["arm","mode","task","scenario","comparison"],as_index=False)[["AUC","paired_mean","win"]].mean())
    for name in ("original","CATCH_common"):
        z=source_rows[source_rows.axis.eq(name)]
        m=z.pivot(index=["task","domain"],columns="arm",values=METRICS)
        effects=[]
        for arm in ("A","B","D","E","F","G"):
            delta=pd.DataFrame({key:m[key]["C"]-m[key][arm] for key in METRICS}).reset_index()
            delta["contrast"]="C minus "+arm
            effects.append(delta)
        direct=pd.concat(effects,ignore_index=True)
        direct.to_csv(output/("table3_by_device_"+name+".csv"),index=False)
        rows=[]
        for (contrast,domain),g in direct.groupby(["contrast","domain"]):
            for metric in METRICS:
                d=g[metric]
                positive=d.clip(lower=0)
                rows.append(dict(contrast=contrast,domain=domain,metric=metric,mean=d.mean(),median=d.median(),
                                 wins=int(d.gt(0).sum()),ties=int(d.eq(0).sum()),losses=int(d.lt(0).sum()),
                                 devices=len(d),max_positive_share=positive.max()/positive.sum() if positive.sum() else np.nan))
        table(output,"table3_structure_"+name,rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    actions=parser.add_subparsers(dest="action",required=True)
    collect_args=actions.add_parser("collect")
    collect_args.add_argument("--axis",type=Path,default=EXTERNAL/"axis_registry.csv")
    collect_args.add_argument("--common",type=Path,default=EXTERNAL/"catch_common"/"planned_catch_axes.csv")
    collect_args.add_argument("--wait",action="store_true")
    publish_args=actions.add_parser("publish")
    publish_args.add_argument("--source",type=Path,default=DOCS/"sealed")
    publish_args.add_argument("--external",type=Path,default=EXTERNAL)
    publish_args.add_argument("--output",type=Path,default=DOCS/"tables")
    args=parser.parse_args()
    if args.action=="collect":
        collect(args.axis,args.common,args.wait)
    else:
        publish(args.source,args.external,args.output)
