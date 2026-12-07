"""Label-side explanation of sealed frozen diagnostics, never model selection."""
import json,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score,roc_auc_score
from .data import ROOT,digest,write
from .attribution import OUT,SEED

def save(root,name,rows):
    t=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    t.to_csv(root/(name+".csv"),index=False)
    (root/(name+".md")).write_text(t.to_markdown(index=False,floatfmt=".6f")+"\n",encoding="utf-8")
    return t

def events(y):
    d=np.diff(np.r_[False,y>0,False].astype(int))
    return list(zip(np.flatnonzero(d==1),np.flatnonzero(d==-1)))

def collect():
    start=time.perf_counter();pub=OUT/"published";pub.mkdir(parents=True,exist_ok=True)
    arrays={};receipts={};panel_receipts={}
    for mode in ("Z","N","U"):
        root=OUT/"query"/mode;rec=json.loads((root/"receipt.json").read_text())
        assert digest(root/"components.npz")==rec["bank"]
        arrays[mode]=dict(np.load(root/"components.npz"));receipts[mode]=rec
        panel_receipts[mode]=json.loads((OUT/"panels"/mode/"receipt.json").read_text())
    assert all(panel_receipts[m]["inputs"]==panel_receipts["Z"]["inputs"] for m in ("N","U"))
    end=arrays["Z"]["ends"]
    assert all(np.array_equal(a["ends"],end) for a in arrays.values())
    # Labels are deliberately imported only after all extraction receipts exist.
    from ..native_fraction.measure import labels
    from ..left_smd_reliability_eval import independent_check
    yall=labels("SWAT");y=(yall[end]>0).astype(int);cum=np.r_[0,np.cumsum(yall>0)]
    clean=cum[end+1]-cum[end-191]==0
    category=np.where(y>0,"event_endpoint",np.where(clean,"full_192_normal","normal_endpoint_event_overlap"))
    groups={k:category==k for k in np.unique(category)}
    vectors={}
    for mode,a in arrays.items():
        for key,v in a.items():
            if key not in ("ends","formal"):vectors[mode+"/"+key]=v
        vectors[mode+"/full_score"]=a["formal"]
    base=ROOT/"banks"/str(SEED)/"base"/"SWAT"/"N"
    br=json.loads((base/"receipt.json").read_text());assert digest(base/"scores.npz")==br["bank"]
    assert br["input"]["panels"]["query"]==[int(end[0]),int(end[-1]+1)]
    assert br["input"]["numeric"]==receipts["Z"]["input"]
    with np.load(base/"scores.npz") as z:vectors["base_N/full_score"]=z["N_query"]
    metrics=[];distribution=[];tail=[];ranks={}
    for name,s in vectors.items():
        assert np.isfinite(s).all()
        ranks[name]=rankdata(s,method="average")/len(s)
        for panel,at in (("original_QUERY",np.ones(len(y),bool)),("full_normal_or_event_diagnostic",clean|(y>0))):
            truth=y[at];score=s[at];ap=average_precision_score(truth,score);roc=roc_auc_score(truth,score)
            check=float(np.max(np.abs(np.asarray(independent_check(truth,score))-[ap,roc])))
            assert check<1e-10
            metrics.append(dict(readout=name,panel=panel,count=int(at.sum()),positives=int(truth.sum()),AP=ap,ROC_AUC=roc,independent_error=check))
        for group,at in groups.items():
            q=np.quantile(s[at],[.05,.5,.95,.99,.999])
            distribution.append(dict(readout=name,group=group,count=int(at.sum()),mean=float(s[at].mean()),
                q05=q[0],median=q[1],q95=q[2],q99=q[3],q999=q[4],rank_mean=float(ranks[name][at].mean())))
        for fraction in (.01,.05):
            top=ranks[name]>=1-fraction
            for group,at in groups.items():tail.append(dict(readout=name,top_fraction=fraction,group=group,
                total_top=int(top.sum()),group_in_top=int((at&top).sum()),group_points=int(at.sum()),
                share_of_top=float((at&top).sum()/top.sum())))
    save(pub,"component_metrics",metrics);save(pub,"score_distributions",distribution);save(pub,"high_score_composition",tail)
    comparisons=[]
    for mode in ("N","U"):
        for variant in ("full","bypass"):
            for c in ("absolute","cosine","score"):comparisons.append((mode+"/"+variant+"_"+c,"Z/"+variant+"_"+c))
        comparisons += [(mode+"/full_source_embed_cosine",mode+"/full_cosine"),
                        (mode+"/full_source_embed_score",mode+"/full_score")]
    for mode in ("Z","N","U"):
        for c in ("absolute","cosine","score"):comparisons.append((mode+"/full_"+c,mode+"/bypass_"+c))
    effect=[];event_rows=[];event_effect=[]
    intervals=events(yall)
    for name,s in vectors.items():
        for event,(lo,hi) in enumerate(intervals):
            at=(end>=lo)&(end<hi)
            if not at.any():continue
            event_rows.append(dict(readout=name,event=event,start=int(lo),stop=int(hi),query_points=int(at.sum()),
                score_mean=float(s[at].mean()),score_median=float(np.median(s[at])),rank_mean=float(ranks[name][at].mean()),
                rank_median=float(np.median(ranks[name][at]))))
    for left,right in comparisons:
        dr=ranks[left]-ranks[right];ds=vectors[left]-vectors[right]
        assert abs(float(dr.sum()))<1e-6  # Rank changes redistribute the same complete QUERY.
        for group,at in groups.items():effect.append(dict(contrast=left+" - "+right,group=group,count=int(at.sum()),
            raw_change_mean=float(ds[at].mean()),raw_change_median=float(np.median(ds[at])),
            rank_change_mean=float(dr[at].mean()),rank_change_median=float(np.median(dr[at])),
            rank_decrease_fraction=float((dr[at]<0).mean()),rank_increase_fraction=float((dr[at]>0).mean())))
        for event,(lo,hi) in enumerate(intervals):
            at=(end>=lo)&(end<hi)
            if not at.any():continue
            event_effect.append(dict(contrast=left+" - "+right,event=event,start=int(lo),stop=int(hi),query_points=int(at.sum()),
                raw_change_mean=float(ds[at].mean()),rank_change_mean=float(dr[at].mean()),
                rank_change_median=float(np.median(dr[at])),rank_decrease_fraction=float((dr[at]<0).mean())))
    save(pub,"rank_effects",effect);save(pub,"event_distributions",event_rows);save(pub,"event_rank_effects",event_effect)
    for table in ("groups","covariance","lag_usage","permutations","scores"):
        chunks=[pd.read_csv(OUT/"panels"/m/(table+".csv")) for m in ("Z","N","U")]
        t=pd.concat(chunks,ignore_index=True)
        def family(s):
            if s.startswith("source_"):return s
            return s.split("/")[0]+("/platform" if "/platform/" in s else "/response")
        t["panel_family"]=t.case.map(family)
        if table=="groups":
            rows=[]
            for key,g in t.groupby(["mode","panel_family","scope","group"]):
                w=g.queries.to_numpy();row=dict(zip(["mode","panel_family","scope","group"],key),queries=float(w.sum()))
                for name in ("logit_m2","within_sender_logit_m2","key_drop_attention_TV","value_reconstruction_m2","value_dot_full"):
                    row[name]=float(np.average(g[name],weights=w)) if w.sum() else 0.
                row["centered_logit_RMS"]=row["logit_m2"]**.5
                row["within_sender_centered_logit_RMS"]=row["within_sender_logit_m2"]**.5
                row["value_reconstruction_RMS"]=row["value_reconstruction_m2"]**.5
                rows.append(row)
            save(pub,"group_usage",rows)
        elif table in ("covariance","lag_usage"):
            keys=["mode","panel_family","scope"]+(["left","right"] if table=="covariance" else ["lag"])
            value="covariance" if table=="covariance" else "mass";rows=[]
            for key,g in t.groupby(keys):
                row=dict(zip(keys,key),queries=float(g.queries.sum()))
                row[value]=float(np.average(g[value],weights=g.queries)) if g.queries.sum() else 0.
                rows.append(row)
            save(pub,"centered_logit_covariance" if table=="covariance" else "lag_attention_mass",rows)
        elif table=="permutations":
            keys=["mode","panel_family"]
            rows=t.groupby(keys)[["legal_candidates","permuted_candidates","singleton_groups","permuted_groups","actual_value_changed_candidates"]].sum().reset_index()
            rows["permutable_candidate_fraction"]=rows.permuted_candidates/rows.legal_candidates
            save(pub,"legal_permutation_coverage",rows)
        else:
            scores=t
    score_index=["mode","case","index","component","unit"]
    baseline=scores[scores.variant.eq("full")].set_index(score_index).score
    rows=[]
    for key,g in scores.groupby(["mode","panel_family","variant","component","unit"]):
        match=g.set_index(score_index);ref=baseline.loc[match.index].to_numpy();s=match.score.to_numpy();d=s-ref
        ref_rms=float(np.sqrt(np.mean(ref*ref)))
        rows.append(dict(zip(["mode","panel_family","variant","component","unit"],key),count=len(g),
            mean_score=float(s.mean()),mean_change=float(d.mean()),median_change=float(np.median(d)),
            RMS_change=float(np.sqrt(np.mean(d*d))),relative_RMS_change=float(np.sqrt(np.mean(d*d))/ref_rms) if ref_rms else np.nan))
    save(pub,"panel_function_effects",rows)
    # Small fixed subset, not another full mechanism/target matrix. No group/task selection.
    meta={v["case"]:v for v in panel_receipts["Z"]["inputs"] if not v["source"]}
    sc=scores[scores.variant.isin(["full","bypass","old_roll","legal_permutation"]) & scores.component.eq("score")]
    rows=[]
    for mode in ("Z","N","U"):
        for case,v in meta.items():
            edit=v["edit"]
            negatives={"delay":"propagated","weak":"clean","propagated":"clean","violation":"propagated"}
            if edit not in negatives:continue
            neg=case.rsplit("/",1)[0]+"/"+negatives[edit]
            if neg not in meta:continue
            for variant in ("full","bypass","old_roll","legal_permutation"):
                for unit in ("system","known_receiver_diagnostic"):
                    a=sc[(sc["mode"]==mode)&sc.case.eq(case)&sc.variant.eq(variant)&sc.unit.eq(unit)].sort_values("index").score.to_numpy()
                    b=sc[(sc["mode"]==mode)&sc.case.eq(neg)&sc.variant.eq(variant)&sc.unit.eq(unit)].sort_values("index").score.to_numpy()
                    assert len(a)==len(b)==8
                    rows.append(dict(mode=mode,bank=v["bank"],family="platform" if "/platform/" in case else "response",
                        lag=v["lag"],noise=v["noise"],variant=variant,unit=unit,comparison=edit+"-"+negatives[edit],
                        count=8,AUC=roc_auc_score(np.r_[np.ones(8),np.zeros(8)],np.r_[a,b]),paired_mean=float((a-b).mean()),win=float((a>b).mean())))
    save(pub,"small_panel_mechanism",rows)
    archived_checks=[]
    zscores=scores[scores["mode"].eq("Z") & scores.component.eq("score") & scores.unit.eq("system")]
    for variant,stage in (("full","Z"),("old_roll","Z_break_kv")):
        folder=ROOT/"mechanisms"/str(SEED)/"full"/stage
        receipt=json.loads((folder/"receipt.json").read_text())
        assert digest(folder/"scores.npz")==receipt["scores"]
        with np.load(folder/"scores.npz") as old:
            for case,v in meta.items():
                key=(f'{v["bank"]}_platform_{v["edit"]}_system' if "/platform/" in case else
                     f'{v["bank"]}_{v["lag"]}_{v["noise"]}_{v["edit"]}_system')
                new=zscores[zscores.case.eq(case)&zscores.variant.eq(variant)].sort_values("index").score.to_numpy()
                error=float(np.max(np.abs(new-old[key][:8])))
                assert error<1e-5,(variant,case,error)
                archived_checks.append(dict(variant=variant,case=case,source_bank=receipt["scores"],count=8,max_error=error))
    save(pub,"archived_panel_replay",archived_checks)
    checks={m:{k:v for k,v in rec.items() if k.startswith("max_") or k in ("checkpoint","bank","seconds","input")} for m,rec in receipts.items()}
    write(pub/"checks.json",checks)
    write(pub/"scope.json",dict(seed=SEED,task="SWAT",query=[int(end[0]),int(end[-1]+1)],
        count=len(end),class_counts={k:int(v.sum()) for k,v in groups.items()},
        event_intervals=sum(bool(((end>=a)&(end<b)).any()) for a,b in intervals),
        source_and_mechanism_inputs=panel_receipts["Z"]["inputs"],base_N_bank=br["bank"],
        panel_output_sha256={m:{p.name:digest(p) for p in (OUT/"panels"/m).glob("*.csv")} for m in ("Z","N","U")},
        query_extraction_receipts=receipts,panel_receipts=panel_receipts,
        actual_query_labels_used_for_training=False,new_training=False,seconds=time.perf_counter()-start))
    plots(pub,metrics,effect)

def plots(root,metrics,effects):
    import matplotlib;matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t=pd.DataFrame(metrics);t=t[t.panel.eq("original_QUERY")].set_index("readout")
    fig,axes=plt.subplots(1,2,figsize=(11,4.4))
    for ax,variant in zip(axes,["full","bypass"]):
        for j,(component,label) in enumerate([("absolute","Absolute reconstruction"),("cosine","Patch cosine"),("score","Combined")]):
            values=[t.loc[m+"/"+variant+"_"+component,"AP"] for m in ("Z","N","U")]
            ax.bar(np.arange(3)+(j-1)*.24,values,.24,label=label)
        ax.set(xticks=np.arange(3),xticklabels=["Z","N","U"],ylabel="AP; original QUERY",ylim=(0,1),title=variant+" (same weights)")
        ax.legend(fontsize=8)
    fig.suptitle("Frozen seed2025 SWaT decomposition; component APs are not additive",fontsize=11)
    fig.tight_layout();fig.savefig(root/"query_decomposition.png",dpi=180);plt.close(fig)
    t=pd.DataFrame(effects);labels=["full_192_normal","event_endpoint"];contrasts=["N/full_absolute - Z/full_absolute","N/full_cosine - Z/full_cosine","N/full_score - Z/full_score"]
    fig,ax=plt.subplots(figsize=(8,4.2))
    for j,group in enumerate(labels):
        z=t[t.group.eq(group)].set_index("contrast")
        ax.bar(np.arange(3)+(j-.5)*.32,[z.loc[c,"rank_change_mean"]*100 for c in contrasts],.32,label=group)
    ax.axhline(0,color="black",lw=.7);ax.set(xticks=np.arange(3),xticklabels=["Absolute","Cosine","Combined"],ylabel="Mean QUERY percentile-rank change (pp)",title="N minus Z; high rank means high anomaly evidence")
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(root/"normal_event_rank_changes.png",dpi=180);plt.close(fig)
