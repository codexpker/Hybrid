"""Mechanism evaluation and post-seal reporting for the fixed development package."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .external_comparison import sha as digest
from .retained_results import table

ROOT = Path("results/lag_masked_context_repair_v1")
SEED = 2025
METRICS = ["AP","ROC_AUC","VUS_PR","VUS_ROC"]
TARGETS = ("PSM","SWAT")


def mechanism(name, *, checkpoint=None, output_root=None):
    import torch
    from . import context_repair as C
    from .context_repair_run import is_repair, open_model, thresholds, weights
    from .data import write
    from .mechanism import generate, regime
    from .model import evaluation_masks

    cp = checkpoint if checkpoint is not None else weights(name)
    model, _ = open_model(cp)
    tau_in, _ = thresholds()
    repair = is_repair(name)
    metrics, corrections, arrays = [], [], {}

    @torch.inference_mode()
    def eval_condition(x, clean, ids, fixed):
        sys, local = [], []
        counts = dict(visible=0, triggered=0, abs_repair=0., edited_visible=0, edited_triggered=0,
                      edited_abs_repair=0., hidden=0, raw_hidden_sse=0., hidden_sse=0.,
                      edited_hidden=0, raw_edited_hidden_sse=0., edited_hidden_sse=0.)
        x = torch.as_tensor(x,device="cuda")
        clean = torch.as_tensor(clean,device="cuda")
        for offset in range(0,len(x),16):
            a = x[offset:offset+16]
            s,l,details = C.score(model,a,tau_in,repair,inspect=True)
            sys.append(s.cpu().numpy())
            local.append(l.cpu().numpy())
            actual = C.patches(a)
            changed = (actual-C.patches(clean[offset:offset+16])).abs()>1e-6
            for m, out in zip(evaluation_masks(a.shape[-1],a.device),details):
                m = m[None].expand(len(a),-1,-1)
                raw = model(a,m,loss=False)["reconstruction"] if repair else out["reconstruction"]
                raw_sq = (actual-raw).square()
                sq = (actual-out["reconstruction"]).square()
                counts["hidden"] += actual.numel()
                counts["raw_hidden_sse"] += float(raw_sq.sum())
                counts["hidden_sse"] += float(sq.sum())
                counts["edited_hidden"] += int(changed.sum())
                counts["edited_hidden_sse"] += float(sq.masked_fill(~changed,0).sum())
                counts["raw_edited_hidden_sse"] += float(raw_sq.masked_fill(~changed,0).sum())
                for outer, view in zip((m,~m),out["views"]):
                    visible = (~outer)[...,None].expand_as(actual)
                    edited = visible & changed
                    adjustment = view["adjustment"].abs()
                    counts["visible"] += int(visible.sum())
                    counts["triggered"] += int(adjustment.ne(0).sum())
                    counts["abs_repair"] += float(adjustment.sum())
                    counts["edited_visible"] += int(edited.sum())
                    counts["edited_triggered"] += int((adjustment.ne(0)&edited).sum())
                    counts["edited_abs_repair"] += float(adjustment.masked_fill(~edited,0).sum())
        corrections.append(dict(**fixed,**counts,trigger_rate=counts["triggered"]/counts["visible"],
            mean_abs_repair=counts["abs_repair"]/counts["visible"],
            changed_visible_trigger_rate=(counts["edited_triggered"]/counts["edited_visible"] if counts["edited_visible"] else None),
            changed_visible_mean_abs_repair=(counts["edited_abs_repair"]/counts["edited_visible"] if counts["edited_visible"] else None),
            raw_hidden_mse=counts["raw_hidden_sse"]/counts["hidden"],hidden_mse=counts["hidden_sse"]/counts["hidden"],
            changed_raw_hidden_mse=(counts["raw_edited_hidden_sse"]/counts["edited_hidden"] if counts["edited_hidden"] else None),
            changed_hidden_mse=(counts["edited_hidden_sse"]/counts["edited_hidden"] if counts["edited_hidden"] else None)))
        system, variables = np.concatenate(sys),np.concatenate(local)
        arrays["_".join(str(v) for v in fixed.values())+"_system"] = system
        arrays["_".join(str(v) for v in fixed.values())+"_variables"] = variables
        return system,variables[np.arange(len(variables)),ids]

    def compare(result, contrasts, fixed):
        for pos,neg in contrasts:
            for i,unit in enumerate(("system","known_receiver_diagnostic")):
                a,b = result[pos][i],result[neg][i]
                metrics.append(dict(**fixed,comparison=pos+"-"+neg,unit=unit,count=len(a),
                                    AUC=roc_auc_score(np.r_[np.ones(len(a)),np.zeros(len(b))],np.r_[a,b]),
                                    paired_mean=float((a-b).mean()),paired_median=float(np.median(a-b)),
                                    win=float(np.mean(a>b))))

    for bank,first,platform,length in (("archived_exposed",680001,721031,192),
          ("resampled_same_assumptions_exposed",848021,948031,192),
          ("fixed_same_process_warmup_discarded",2026120500,2026121500,384)):
        for lag in (4,8,16):
            for noise in (.04,.4):
                result = {}
                for edit in ("clean","propagated","delay","weak"):
                    records = [generate(first+i,lag,noise,edit,n=length) for i in range(96)]
                    x = np.stack([row[0][-192:] for row in records])
                    ids = np.asarray([row[2] for row in records])
                    if edit=="clean":
                        baseline=x
                    result[edit] = eval_condition(x,baseline,ids,dict(bank=bank,lag=lag,noise=noise,edit=edit))
                compare(result,(("delay","propagated"),("weak","clean"),("propagated","clean")),
                        dict(bank=bank,lag=lag,noise=noise,endpoint=length-1,window_start=length-192))
        values,ids = regime(platform,96)
        result = {edit:eval_condition(x,values["clean"],ids.cpu().numpy(),dict(bank=bank,lag=8,noise=.1,edit=edit))
                  for edit,x in values.items()}
        compare(result,(("violation","propagated"),("propagated","clean")),
                dict(bank=bank,lag=8,noise=.1,endpoint=191,window_start=0))
    dst = (ROOT if output_root is None else output_root)/"mechanisms"/name
    dst.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(metrics).to_csv(dst/"metrics.csv",index=False)
    pd.DataFrame(corrections).to_csv(dst/"corrections.csv",index=False)
    np.savez_compressed(dst/"scores.npz",**arrays)
    write(dst/"receipt.json",dict(name=name,checkpoint=digest(cp),scores=digest(dst/"scores.npz"),
                                 development_exposure=True,positions_unknown_in_system=True,rows=len(metrics)))


def collect(external):
    from .context_repair_run import bank_path, folder, read, specification, weights
    from .data import write
    from ..native_fraction.revision_metrics import measure

    spec = specification()
    q = ROOT/"queue"
    assert all(Path(j["output"]).exists() and (q/(j["id"]+".completed.json")).exists() for j in spec)
    source_rows, target_normal, curves, identities, bank_inputs = [],[],[],[],[]
    entities = []
    axes = pd.read_csv(external/"axis_registry.csv").set_index(["task","panel"])
    for j in spec:
        if j["kind"]=="fit":
            name=j["name"]
            metadata=read(folder(name)/"done.json")
            assert metadata["steps"]==(800 if j["mode"] in ("prepare","source") else 2000)
            assert metadata["selected_sha"]==digest(weights(name))
            assert not metadata["target_labels_read"]
            identities.append(dict(endpoint=name,**metadata))
            diag=read(folder(name)/"diagnostics.json")
            source_rows.extend(dict(endpoint=name,**r) for r in diag.get("selected_source",[]))
            for key in ("normal_target","normal_target_at_Z"):
                target_normal.extend(dict(endpoint=name,**r) for r in diag.get(key,[]))
            for r in read(folder(name)/"curve.json") if j["mode"] in ("prepare","source") else []:
                curves.extend(dict(endpoint=name,step=r["step"],select_objective=r["select"],**p) for p in r["panel"])
        if j["kind"]=="score":
            name,task=j["name"],j["task"]
            file=bank_path(name,task)/"receipt.json"
            receipt=read(file)
            assert receipt["parent"]==digest(weights(name)) and receipt["bank"]==digest(file.parent/"scores.npz")
            assert receipt["calibration"]==digest(ROOT/"calibration.json")
            assert receipt["mask_pairs"]==5 and receipt["window"]==192
            bank_inputs.append(receipt)
    with ProcessPoolExecutor(max_workers=8) as pool:
        list(pool.map(measure,[Path(j["output"]) for j in spec if j["kind"]=="score"]))
    for j in spec:
        if j["kind"]=="score":
            frame=pd.read_csv(Path(j["output"]).parent/"metrics.csv")
            assert frame.name.eq(j["name"]).all()
            entities.append(frame)
    for task in sorted(set(r["task"] for r in bank_inputs)):
        old=Path("results/lag_masked_v1/banks/2025/full")/task/"Z"
        frame=pd.read_csv(old/"metrics.csv")
        assert frame.parent.eq(read(ROOT/"parent_audit.json")["parent"]["selected_sha"]).all()
        frame["name"]="R0"
        entities.append(frame)
    entity=pd.concat(entities,ignore_index=True)
    assert not entity.duplicated(["name","task","panel"]).any()
    for r in entity.itertuples():
        ref=axes.loc[r.task,r.panel]
        assert (r.start,r.stop,r.positives)==(ref.start,ref.stop,ref.positives)
    assert entity.check.max()<1e-10 and entity.seed.eq(SEED).all()
    entity["domain"]=entity.task.where(~entity.task.str.startswith("machine-"),"SMD")
    summary=entity.groupby(["panel","domain","name"])[METRICS].mean().reset_index()
    summary["devices"]=entity.groupby(["panel","domain","name"]).size().to_numpy()
    assert summary.loc[summary.domain.eq("SMD"),"devices"].eq(28).all()
    pairs = []
    for (panel,task),part in entity.groupby(["panel","task"]):
        index=part.set_index("name")
        contrasts=[("raw_P","R0"),("repair_P","raw_P"),("repair","raw"),
                   ("raw","raw_P"),("repair","repair_P")]
        if panel=="query" and task in TARGETS:
            for arm in ("raw","repair"):
                for objective in ("q","h"):
                    name=f"{arm}_U_{task}_{objective}"
                    contrasts.extend([(name,arm),(name,arm+"_S")])
                contrasts.append((f"{arm}_U_{task}_h",f"{arm}_U_{task}_q"))
                if task=="SWAT":
                    contrasts.extend([(arm+"_N_SWAT",arm),(arm+"_N_SWAT",f"{arm}_U_SWAT_q")])
            contrasts.extend((f"repair_U_{task}_{objective}",f"raw_U_{task}_{objective}") for objective in ("q","h"))
            contrasts.append(("repair_S","raw_S"))
            if task=="SWAT":
                contrasts.append(("repair_N_SWAT","raw_N_SWAT"))
        for first,second in contrasts:
            assert first in index.index and second in index.index,(task,panel,first,second)
            pairs.append(dict(panel=panel,task=task,domain=part.domain.iloc[0],left=first,right=second,
                              **(index.loc[first,METRICS]-index.loc[second,METRICS]).to_dict()))
        if panel=="query" and task in TARGETS:
            h=(index.loc[f"repair_U_{task}_h",METRICS]-index.loc[f"repair_U_{task}_q",METRICS])
            q=(index.loc[f"raw_U_{task}_h",METRICS]-index.loc[f"raw_U_{task}_q",METRICS])
            pairs.append(dict(panel=panel,task=task,domain=part.domain.iloc[0],
                              left="repair×Huber",right="additive contrasts",**(h-q).to_dict()))
    pairs=pd.DataFrame(pairs)
    pair_summaries = []
    for group,part in pairs.groupby(["panel","domain","left","right"]):
        panel,domain,left,right = group
        row = dict(panel=panel,domain=domain,left=left,right=right,devices=len(part),**part[METRICS].mean().to_dict())
        ap=part.AP
        row.update(AP_device_median=ap.median(),AP_wins=int((ap>1e-12).sum()),
                   AP_losses=int((ap< -1e-12).sum()),AP_ties=int((ap.abs()<=1e-12).sum()))
        pair_summaries.append(row)
    mech, corrections = [], []
    for j in spec:
        if j["kind"]=="mechanism":
            dest=Path(j["output"]).parent
            receipt=read(Path(j["output"]))
            assert receipt["checkpoint"]==digest(weights(j["name"])) and receipt["scores"]==digest(dest/"scores.npz")
            a,b=pd.read_csv(dest/"metrics.csv"),pd.read_csv(dest/"corrections.csv")
            assert len(a)==120 and len(b)==81
            mech.append(a.assign(endpoint=j["name"]))
            corrections.append(b.assign(endpoint=j["name"]))
    source_rows.extend(dict(endpoint=arm+"_P",**row) for arm,rows in read(ROOT/"zero_source_risk.json").items() for row in rows)
    costs=[read(ROOT/"queue"/(j["id"]+".completed.json")) for j in spec]
    dest=ROOT/"published"
    dest.mkdir(exist_ok=True)
    for name,rows in (("entity",entity),("absolute",summary),("paired_device",pairs),("paired",pair_summaries),
                      ("normal_source",source_rows),("source_select_curve",curves),("normal_target",target_normal),
                      ("mechanisms",pd.concat(mech,ignore_index=True)),("corrections",pd.concat(corrections,ignore_index=True)),
                      ("costs",costs)):
        table(dest,name,rows)
    write(dest/"identity.json",dict(training=identities,banks=bank_inputs))
    write(dest/"completion.json",dict(train=15,bank_count=len(bank_inputs),mechanism_count=len(mech),SMD_devices=28,
        seed=SEED,raw_entity_rows=len(entity),cost_process_hours=sum(r["seconds"] for r in costs)/3600,
        metric_check_max=float(entity.check.max()),no_new_F=True,all_development_exposed=True,
        hashes={p.name:digest(p) for p in dest.iterdir() if p.suffix in (".csv",".json") and p.name!="completion.json"}))


def publish(source, external, output):
    """User-facing three sets of tables built from sealed CSV, no model imports."""
    receipt=json.loads((source/"completion.json").read_text())
    for f,sha in receipt["hashes"].items():
        assert digest(source/f)==sha
    rows=pd.read_csv(source/"absolute.csv",float_precision="round_trip")
    public=rows[rows.panel.eq("public")].copy()
    query=rows[rows.panel.eq("query")].copy()
    def display_name(r):
        return dict(R0="Original lag_masked R0",raw_P="Raw at P",repair_P="Repair at P",
                    raw="Raw Z",repair="Repair Z").get(r,r)

    def comparison(new, refs):
        out=[]
        for f,group in refs:
            old=pd.read_csv(external/f,float_precision="round_trip")
            if f=="mixed_query.csv":
                old=old[old.domain.isin(TARGETS)]
            old=old.assign(permission=group, provenance=f)
            out.append(old)
        new=new.assign(model=new.name.map(display_name),mode=new.name,
                       training_seeds=1,seed_scope="Network seed2025",entities=new.devices,
                       context="W192/P16 full lag_masked",
                       availability="W192 endpoint, five fixed outer pairs",
                       permission=new.name.map(lambda s:"Known target normal + source" if "_N_" in s else
                         "Mixed target + normal source replay" if "_U_" in s else
                         "Shared normal source continuation" if "_S" in s else "Shared normal source"),
                       training="Normal TEP+HAI, original preprocessing; see Z/U/S/N permission",
                       provenance="Strict seed2025 development pair")
        joined=pd.concat(out+[new],ignore_index=True)
        cols=["domain","model","mode","permission","training","training_seeds","seed_scope","entities",
              "context","availability","provenance"]+sum(([k,k+"_sd"] for k in METRICS),[])
        return joined[cols]

    from .projection_results import publication_table
    output.mkdir(parents=True,exist_ok=True)
    exposure="All current targets have prior development exposure. R0 retains its original selected checkpoint."
    publication_table(output,"table1_public",comparison(public,[("public_normal.csv","Target-normal training"),("public_frozen.csv","Pretrained/shared-source frozen")]), additional_note=exposure)
    publication_table(output,"table2_target",comparison(query,[("mixed_query.csv","Archived mixed-target references")]), additional_note=exposure)
    factorial=query[query.name.str.contains("_U_")].copy()
    factorial["context"]=factorial.name.str.split("_").str[0]
    factorial["objective"]=np.where(factorial.name.str.endswith("_h"),"Huber","quadratic")
    table(output,"table3_factorial",factorial[["domain","context","objective",*METRICS]])
    for name,key in (("table2_pairs","paired"),("table3_mechanisms","mechanisms"),
                     ("table3_corrections","corrections"),("normal_target","normal_target"),
                     ("normal_source","normal_source"),("source_curves","source_select_curve")):
        table(output,name,pd.read_csv(source/(key+".csv"),float_precision="round_trip"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--external",type=Path,required=True)
    p.add_argument("--wait",action="store_true")
    p.add_argument("--publish-from",type=Path)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.publish_from:
        publish(a.publish_from,a.external,a.output)
        return
    if a.wait:
        from .context_repair_run import specification
        spec=specification()
        q=ROOT/"queue"
        while not all(Path(r["output"]).exists() and (q/(r["id"]+".completed.json")).exists() for r in spec):
            if list(q.glob("*.failed.json")):
                raise RuntimeError("Resolve a failed registered job before collecting results")
            time.sleep(30)
    collect(a.external)


if __name__=="__main__":
    main()
