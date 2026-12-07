"""Exactly five registered permission endpoints; no performance-dependent gates."""
import argparse,json,os,time,traceback
from pathlib import Path
from .data import write,digest
from .engine import run_root,model_path,train_target,score_target

SEED=2025
RULE="freeze_read"

def jobs():
    root=run_root(RULE);rows=[]
    for mode,task in (("N","PSM"),("U","PSM"),("N","SWAT"),("U","SWAT"),("S",None)):
        dst=model_path(SEED,"full",mode,task,RULE)
        id=mode+("_"+task if task else "")
        rows.append(dict(id="fit_"+id,kind="fit",mode=mode,task=task,need=[],output=str(dst/"done.json")))
        for t in (["PSM","SWAT"] if task is None else [task]):
            rows.append(dict(id="score_"+mode+"_"+t,kind="score",mode=mode,task=t,
                need=[str(dst/"done.json")],output=str(root/"banks"/str(SEED)/"full"/t/mode/"receipt.json")))
        rows.append(dict(id="mechanism_"+id,kind="mechanism",mode=mode,task=task,
            need=[str(dst/"done.json")],output=str(root/"mechanisms"/str(SEED)/"full"/id/"receipt.json")))
    return sorted(rows,key=lambda j:{"fit":0,"score":1,"mechanism":2}[j["kind"]])

def worker(index):
    root=run_root(RULE)/"queue";root.mkdir(parents=True,exist_ok=True)
    todo=jobs();manifest=root/"manifest.json"
    if manifest.exists():assert json.loads(manifest.read_text())==todo
    else:write(manifest,todo)
    while True:
        selected=None
        for j in todo:
            if Path(j["output"]).exists() or (root/(j["id"]+".failed.json")).exists():continue
            if not all(Path(p).exists() for p in j["need"]):continue
            lock=root/(j["id"]+".lock")
            try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
            except FileExistsError:continue
            if Path(j["output"]).exists():os.close(fd);lock.unlink();continue
            os.write(fd,json.dumps(dict(pid=os.getpid(),worker=index,time=time.time())).encode());os.close(fd)
            selected=j;break
        if selected is None:
            remaining=[j for j in todo if not Path(j["output"]).exists()]
            if not remaining:write(root/f"worker{index}_done.json",dict(time=time.time()));return
            if all((root/(j["id"]+".failed.json")).exists() for j in remaining):return
            time.sleep(15);continue
        j=selected;start=time.perf_counter()
        write(root/f"worker{index}_status.json",dict(job=j["id"],time=time.time()))
        print(json.dumps(dict(start=j)),flush=True)
        try:
            if j["kind"]=="fit":train_target(SEED,"full",j["mode"],j["task"],update_rule=RULE)
            elif j["kind"]=="score":score_target(SEED,"full",j["mode"],j["task"],batch=64,update_rule=RULE)
            else:
                from .mechanism import run
                run(SEED,"full",j["mode"],j["task"],update_rule=RULE)
            assert Path(j["output"]).exists()
            write(root/(j["id"]+".completed.json"),dict(worker=index,seconds=time.perf_counter()-start,output=j["output"]))
        except Exception:
            write(root/(j["id"]+".failed.json"),dict(worker=index,seconds=time.perf_counter()-start,error=traceback.format_exc()))
            print(traceback.format_exc(),flush=True)
        finally:(root/(j["id"]+".lock")).unlink(missing_ok=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--worker",type=int,required=True)
    worker(p.parse_args().worker)
