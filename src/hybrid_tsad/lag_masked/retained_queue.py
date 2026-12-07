"""Fixed 31 fits, 60 QUERY banks, 31 mechanism and 31 swap jobs; no metric gates."""
import argparse,json,time,traceback,os,gc
from pathlib import Path
from .data import write,tasks,digest
from .engine import run_root,model_path,train_target,score_target

RULE="retain_increment"
SEED=2025


def jobs():
    root=run_root(RULE);targets=tasks()
    assert len(targets)==30 and len([t for t in targets if t.startswith("machine-")])==28
    rows=[]
    def fit(mode,task):
        tag=mode+("_"+task if task else "")
        dst=model_path(SEED,"full",mode,task,RULE)
        rows.append(dict(id="fit_"+tag,kind="fit",mode=mode,task=task,need=[],output=str(dst/"done.json")))
    def score(mode,task):
        dst=model_path(SEED,"full",mode,None if mode=="S" else task,RULE)
        rows.append(dict(id="score_"+mode+"_"+task,kind="score",mode=mode,task=task,
            need=[str(dst/"done.json")],output=str(root/"banks"/str(SEED)/"full"/task/mode/"receipt.json")))
    def mechanism(mode,task):
        tag=mode+("_"+task if task else "")
        dst=model_path(SEED,"full",mode,task,RULE)
        rows.append(dict(id="mechanism_"+tag,kind="mechanism",mode=mode,task=task,
            need=[str(dst/"done.json")],output=str(root/"mechanisms"/str(SEED)/"full"/tag/"receipt.json")))
    def swap(task,mode="U"):
        rows.append(dict(id="swap_"+mode+"_"+task,kind="swap",mode=mode,task=task,need=[],
            output=str(root/"swaps"/task/mode/"receipt.json")))
    # Four independent first jobs give training and attribution immediate slots.
    fit("S",None);fit("U","PSM");fit("U","SWAT");swap("SWAT","N")
    for task in targets:
        if task not in ("PSM","SWAT"):fit("U",task)
        score("U",task);score("S",task);mechanism("U",task);swap(task)
    mechanism("S",None)
    assert len(rows)==153 and len({r["id"] for r in rows})==153
    return rows


def worker(index):
    import fcntl
    from .mechanism import run
    root=run_root(RULE)/"queue";root.mkdir(parents=True,exist_ok=True)
    spec=jobs();manifest=root/"manifest.json"
    if manifest.exists():assert json.loads(manifest.read_text())==spec
    else:write(manifest,spec)
    check=run_root(RULE)/"checks.json"
    witness=json.loads(check.read_text())
    assert witness["parent_sha256"]==digest(model_path(SEED,"full")/"selected.pt")
    assert witness["frozen_increment_before_after_max_error"]==0
    started=time.time()
    while True:
        selected=None;handle=None
        for j in spec:
            if Path(j["output"]).exists() or (root/(j["id"]+".failed.json")).exists():continue
            if not all(Path(p).exists() for p in j["need"]):continue
            f=(root/(j["id"]+".lock")).open("a+")
            try:fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:f.close();continue
            if Path(j["output"]).exists():f.close();continue
            selected,handle=j,f;break
        if selected is None:
            missing=[j for j in spec if not Path(j["output"]).exists()]
            failed=list(root.glob("*.failed.json"))
            if not missing:
                write(root/f"worker{index}_done.json",dict(finished=time.time(),seconds=time.time()-started));return
            if failed:
                write(root/f"worker{index}_blocked.json",dict(failures=[str(p) for p in failed],remaining=len(missing)))
                return
            time.sleep(15);continue
        j=selected;start=time.perf_counter()
        write(root/f"worker{index}_status.json",dict(job=j["id"],kind=j["kind"],started=time.time(),pid=os.getpid()))
        print(json.dumps(dict(start=j)),flush=True)
        try:
            if j["kind"]=="fit":train_target(SEED,"full",j["mode"],j["task"],update_rule=RULE)
            elif j["kind"]=="score":score_target(SEED,"full",j["mode"],j["task"],batch=64,update_rule=RULE)
            elif j["kind"]=="mechanism":run(SEED,"full",j["mode"],j["task"],update_rule=RULE)
            else:
                from .retained_swap import run as swap_run
                swap_run(j["task"],j["mode"])
            assert Path(j["output"]).exists()
            write(root/(j["id"]+".completed.json"),dict(worker=index,kind=j["kind"],job=j["id"],
                seconds=time.perf_counter()-start,output=j["output"]))
        except Exception:
            write(root/(j["id"]+".failed.json"),dict(worker=index,kind=j["kind"],job=j["id"],
                seconds=time.perf_counter()-start,error=traceback.format_exc()))
            print(traceback.format_exc(),flush=True)
        finally:
            handle.close();gc.collect()
            import torch
            torch.cuda.empty_cache()


def status():
    root=run_root(RULE)/"queue";spec=jobs()
    return dict(total=len(spec),completed=sum(Path(j["output"]).exists() for j in spec),
        by_kind={k:dict(planned=sum(j["kind"]==k for j in spec),
            complete=sum(j["kind"]==k and Path(j["output"]).exists() for j in spec))
                 for k in ("fit","score","mechanism","swap")},
        failed=[str(p) for p in root.glob("*.failed.json")],
        workers=[json.loads(p.read_text()) for p in root.glob("worker*_status.json")])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--worker",type=int);p.add_argument("--status",action="store_true")
    a=p.parse_args()
    if a.status:print(json.dumps(status()),flush=True)
    elif a.worker is not None:worker(a.worker)
    else:p.error("Choose --worker INDEX or --status")
