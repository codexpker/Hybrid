"""Write a scope-checked snapshot of matched F contrasts and target-only initialization."""
import argparse
from pathlib import Path

import pandas as pd
from range_c_paper_supplement import WORK, METRICS, ARMS, collect, domain, export


def publish(require_complete=False):
    x=pd.read_csv(WORK/"entity.csv",float_precision="round_trip")
    x=x[x.axis=="original"]
    project=x[x.arm.isin(ARMS)&x["mode"].isin(["F","normal_support","scratch_F","N","scratch_N"])]
    project=project.drop_duplicates(["task","arm","mode","panel","seed"])
    unique=project.drop_duplicates(["task","arm","mode","seed"])
    # External methods can have partial or off-axis coverage; count their sealed input identities.
    raw=pd.read_csv(WORK/"entity.csv",float_precision="round_trip")
    ext=raw[raw["mode"]=="target_normal"].drop_duplicates(["task","arm","seed"])
    n=unique["mode"].isin(["N","scratch_N"]).sum()
    f=len(unique)-n
    if require_complete and (n,f,len(ext))!=(360,156,90):
        raise RuntimeError(f"Incomplete snapshot: N {n}, F/support {f}, external {len(ext)}")
    if require_complete:
        from itertools import product
        tasks=set(raw[raw["mode"]=="target_normal"].task)
        assert len(tasks)==30 and {"PSM","SWAT"}.issubset(tasks)
        seeds=(2025,2026,2027)
        # The archived fixed-event cohort is independent of the completion snapshot.
        qualified=set(pd.read_csv(WORK.parent/"confirmation/sealed/entity.csv").query("mode=='F'").task)
        assert len(qualified)==12
        needed=set(product(tasks,ARMS,["N","scratch_N"],seeds,["query","public"]))
        needed.update((t,a,m,s,"query") for t,a,m,s in product(qualified,ARMS,["F","normal_support","scratch_F"],seeds)
                      if s!=2025 or (a,m)==("A","scratch_F"))
        assert set(project[["task","arm","mode","seed","panel"]].itertuples(index=False,name=None))==needed
        assert set(ext[["task","arm"]].itertuples(index=False,name=None))==set(product(tasks,["TranAD","AnomalyTransformer","GDN"]))
    _,_,pairs=collect()
    export()
    notes=[f"Target-only normal training: {n}/360. Additional fixed-support endpoints: {f}/156. External endpoints: {len(ext)}/90.",
           "The three-seed contrasts below require all seeds and the entire cohort for that dataset. Device means are computed before seed dispersion. Public N and isolated QUERY are reported separately."]
    rows=[]
    for contrast,g in pairs.groupby("contrast"):
        for d,z in g.groupby(domain(g.task)):
            per=z.groupby("seed")
            expected=10 if d=="SMD" else 1
            if len(per)!=3 or any(len(v)!=expected for _,v in per):
                continue
            mean=per[METRICS].mean()
            rows.append(dict(domain=d,panel="QUERY",contrast=contrast,devices=expected,seeds=3,
                             **mean.mean().to_dict(),**mean.std().add_suffix("_sd").to_dict()))
    normal=project[project["mode"].isin(["N","scratch_N"])]
    if not normal.empty:
        keys=["task","arm","seed","panel","start","stop"]
        a=normal[normal["mode"]=="N"].set_index(keys)[METRICS]
        b=normal[normal["mode"]=="scratch_N"].set_index(keys)[METRICS]
        paired=(a-b).dropna().reset_index()
        paired.to_csv(WORK/"normal_init_pairs.csv",index=False)
        for (arm,axis),group in paired.groupby(["arm","panel"]):
            for d,z in group.groupby(domain(group.task)):
                per=z.groupby("seed")
                expected=28 if d=="SMD" else 1
                if len(per)!=3 or any(len(v)!=expected for _,v in per):
                    continue
                mean=per[METRICS].mean()
                rows.append(dict(domain=d,panel=axis.upper(),contrast=ARMS[arm]+" N source init minus random init",
                                 devices=expected,seeds=3,**mean.mean().to_dict(),
                                 **mean.std().add_suffix("_sd").to_dict()))
    summary=pd.DataFrame(rows)
    summary.to_csv(WORK/"target_paired_summary.csv",index=False)
    if not summary.empty:
        notes.append(summary[["domain","panel","contrast","devices",*METRICS]].to_markdown(index=False,floatfmt=".4f"))
    notes.append("[All fixed-support pairs](fewshot_pairs.csv) · [Target-only initialization pairs](normal_init_pairs.csv) · [Seed SD](target_paired_summary.csv)")
    (WORK/"STATUS.md").write_text("# Unified target experiment results\n\n"+"\n\n".join(notes)+"\n",encoding="utf-8")
    print(notes[0])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete",action="store_true")
    publish(parser.parse_args().require_complete)
