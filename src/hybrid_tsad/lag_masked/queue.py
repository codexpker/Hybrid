"""Four independent GPU workers share an explicit dependency DAG, no result gates."""
import os,json,time,traceback
from pathlib import Path
from .data import ROOT,tasks,Target,write,digest
from .engine import model_path

def jobs():
    all_tasks=tasks()
    eligible=[t for t in all_tasks if Target(t).identity["eligible"]]
    result=[]
    def add(id,kind,need,output,**kw):
        result.append(dict(id=id,kind=kind,need=[str(p) for p in need],output=str(output),**kw))
    for seed in (2025,2026,2027):
        warm=model_path(seed,"base","warm")
        add(f"warm_{seed}","source",[],warm/"done.json",seed=seed,arm="base",stage="warm")
    for seed in (2025,2026,2027):
        arms=("base","full","alpha0","alpha1","self","lag0") if seed==2025 else ("base","full")
        for arm in arms:
            source=model_path(seed,arm)
            add(f"check_{seed}_{arm}","selected_check",[source/"done.json"],
                source/"selected_check.json",seed=seed,arm=arm)
            add(f"source_{seed}_{arm}","source",[model_path(seed,"base","warm")/"done.json"],
                source/"done.json",seed=seed,arm=arm,stage="source")
            for task in all_tasks:
                add(f"Z_{seed}_{arm}_{task}","score",[source/"done.json"],
                    ROOT/"banks"/str(seed)/arm/task/"Z"/"receipt.json",
                    seed=seed,arm=arm,stage="Z",task=task)
    # Source and structural Z lead. No target AP or proxy threshold controls any job.
    for seed in (2025,2026,2027):
        for arm in ("base","full"):
            source=model_path(seed,arm)
            for mode in ("S","U","F","normal_support","scratch_F","N","scratch_N"):
                ts=[None] if mode=="S" else (eligible if mode in ("F","normal_support","scratch_F") else all_tasks)
                for task in ts:
                    dst=model_path(seed,arm,mode,task)
                    add(f"fit_{seed}_{arm}_{mode}_{task}","adapt",[source/"done.json"],dst/"done.json",
                        seed=seed,arm=arm,mode=mode,task=task)
                    for target in (all_tasks if task is None else [task]):
                        add(f"score_{seed}_{arm}_{mode}_{target}","score",[dst/"done.json"],
                            ROOT/"banks"/str(seed)/arm/target/mode/"receipt.json",
                            seed=seed,arm=arm,stage=mode,task=target)
    # Fixed same-weight explanation controls, source only, first development seed.
    for task in all_tasks:
        for name,kw in (("alpha_override",{"alpha_override":"source_mean"}),("break_kv",{"break_kv":True})):
            add(f"control_{name}_{task}","score_control",[model_path(2025,"full")/"done.json"],
                ROOT/"banks"/"2025"/"full"/task/("Z_"+name)/"receipt.json",
                seed=2025,arm="full",stage="Z",task=task,intervention=kw)
    for seed in (2025,2026,2027):
        arms=("base","full","alpha0","alpha1","self","lag0") if seed==2025 else ("base","full")
        for arm in arms:
            add(f"mechanism_{seed}_{arm}_Z","mechanism",[model_path(seed,arm)/"done.json"],
                ROOT/"mechanisms"/str(seed)/arm/"Z"/"receipt.json",seed=seed,arm=arm,stage="Z",task=None)
            if seed==2025 and arm in ("base","full"):
                for stage in ("S","U","F","normal_support","scratch_F"):
                    ts=[None] if stage=="S" else ["PSM","SWAT"]
                    for task in ts:
                        add(f"mechanism_{seed}_{arm}_{stage}_{task}","mechanism",
                            [model_path(seed,arm,stage,task)/"done.json"],
                            ROOT/"mechanisms"/str(seed)/arm/(stage if task is None else stage+"_"+task)/"receipt.json",
                            seed=seed,arm=arm,stage=stage,task=task)
    for job in result:
        if job["kind"] in ("score","score_control","adapt","mechanism"):
            check=model_path(job["seed"],job["arm"])/"selected_check.json"
            job["need"].append(str(check))
    def priority(j):
        # Readiness is never conditional on AP/AUC. Bring paired development-domain
        # learning forward, then complete every declared device and repeat.
        if j["kind"]=="source":return (0,)
        if j["kind"] in ("selected_check","mechanism"):return (1,)
        mode=j.get("mode",j.get("stage"))
        if mode in ("N","scratch_N"):return (6,j["seed"],all_tasks.index(j["task"]))
        if j["seed"]==2025:
            if j["kind"]=="adapt" and mode=="S":return (2,-1)
            if mode!="Z" and j.get("task") in ("PSM","SWAT"):
                return (2,all_tasks.index(j["task"]),{"U":0,"S":1,"F":2,"normal_support":3,"scratch_F":4}[mode],
                        0 if j["arm"]=="base" else 1,0 if j["kind"]=="adapt" else 1)
            if j["kind"]=="score_control" or mode=="Z":return (3,)
            return (4,all_tasks.index(j["task"]),{"U":0,"S":1,"F":2,"normal_support":3,"scratch_F":4}[mode],
                    0 if j["arm"]=="base" else 1,0 if j["kind"]=="adapt" else 1)
        # Same complete endpoint set at the two matched repetition seeds.
        return (5,j["seed"],all_tasks.index(j["task"]) if j.get("task") else -1,
                0 if mode=="Z" else 1)
    return sorted(result,key=priority)

def source_mean(seed=2025):
    import torch,numpy as np
    from .engine import load
    from .data import Source
    from .model import evaluation_masks
    path=model_path(seed,"full")/"select_alpha.json"
    if path.exists():return json.loads(path.read_text())["mean"]
    m,_=load(model_path(seed,"full")/"selected.pt");m.eval();src=Source();a=[]
    with torch.inference_mode():
        for d in range(2):
            rows=src.panel("select",d)
            values=[]
            for j in range(0,len(rows),4):
                rr=rows[j:j+4]
                x=torch.as_tensor(src.windows(d,[v[0] for v in rr],[v[1] for v in rr],"select"),device="cuda")
                for mask in evaluation_masks(x.shape[-1],"cuda"):
                    ma=mask[None].expand(len(x),-1,-1)
                    for view in (ma,~ma):
                        _,v=m.view(x,view,details=True)
                        values.extend(v["alpha"].cpu().flatten().tolist())
            a.append(float(np.mean(values)))
    out=float(np.mean(a));write(path,dict(mean=out,source_means=a,permission="SOURCE SELECT only"));return out

def worker(index):
    import torch
    from . import engine
    torch.set_num_threads(1)
    root=ROOT/"queue";root.mkdir(parents=True,exist_ok=True)
    todo=jobs()
    manifest=root/"manifest.json"
    if not manifest.exists():write(manifest,todo)
    while True:
        selected=None;fd=None
        for j in todo:
            if Path(j["output"]).exists() or (root/(j["id"]+".failed.json")).exists():continue
            if not all(Path(p).exists() for p in j["need"]):continue
            lock=root/(j["id"]+".lock")
            try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
            except FileExistsError:continue
            # Guard completion race after the scan and before claim.
            if Path(j["output"]).exists():
                os.close(fd);lock.unlink();continue
            os.write(fd,json.dumps(dict(pid=os.getpid(),worker=index,start=time.time())).encode());os.close(fd)
            selected=j;break
        if selected is None:
            remaining=[j for j in todo if not Path(j["output"]).exists()]
            if not remaining:
                write(root/f"worker{index}_done.json",dict(time=time.time()));return
            write(root/f"worker{index}_status.json",dict(time=time.time(),waiting=len(remaining)))
            time.sleep(20);continue
        j=selected;print(json.dumps(dict(start=j)),flush=True)
        write(root/f"worker{index}_status.json",dict(time=time.time(),job=j["id"]))
        start=time.time()
        try:
            kw={k:v for k,v in j.items() if k not in ("id","kind","need","output")}
            if j["kind"]=="source":engine.train_source(**kw)
            elif j["kind"]=="adapt":engine.train_target(**kw)
            elif j["kind"]=="selected_check":
                from .selected_check import run
                run(**kw)
            elif j["kind"]=="mechanism":
                from .mechanism import run
                run(**kw)
            else:
                if j["kind"]=="score_control" and kw["intervention"].get("alpha_override")=="source_mean":
                    kw["intervention"]["alpha_override"]=source_mean(kw["seed"])
                engine.score_target(**kw,batch=64)
            write(root/(j["id"]+".completed.json"),dict(seconds=time.time()-start,worker=index,output=j["output"]))
        except Exception:
            write(root/(j["id"]+".failed.json"),dict(seconds=time.time()-start,error=traceback.format_exc(),job=j))
            print(traceback.format_exc(),flush=True)
        finally:
            (root/(j["id"]+".lock")).unlink(missing_ok=True)
