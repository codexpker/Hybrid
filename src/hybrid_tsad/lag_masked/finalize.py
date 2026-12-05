"""Complete the fixed queue with CPU result collection, never additional training."""
import argparse,json,time,subprocess,sys
from pathlib import Path
from .data import ROOT,write
from .queue import jobs
from . import results
import importlib

def run(builder,wait_hours=48):
    plan=jobs();start=time.time();deadline=start+wait_hours*3600;last=None
    while time.time()<deadline:
        remaining=[j for j in plan if not Path(j["output"]).exists()]
        failures=list((ROOT/"queue").glob("*.failed.json"))
        key=(len(remaining),len(failures))
        if key!=last:
            write(ROOT/"finalizer_state.json",dict(state="waiting_fixed_jobs",remaining=len(remaining),
                  failure_markers=len(failures),no_training_launched=True,epoch=time.time()))
            print(json.dumps(dict(remaining=len(remaining),failure_markers=len(failures))),flush=True);last=key
        workers_done=all((ROOT/"queue"/f"worker{i}_done.json").exists() for i in range(4))
        if not remaining and not failures and workers_done:
            write(ROOT/"finalizer_state.json",dict(state="collecting_sealed_banks",epoch=time.time()))
            while not importlib.reload(results).collect():time.sleep(10)
            command=[sys.executable,str(builder),"--root",str(ROOT/"published")]
            subprocess.run(command,check=True)
            write(ROOT/"delivery_ready.json",dict(epoch=time.time(),fixed_jobs=len(plan),
                  tables_and_plots_built=True,model_validity_not_implied=True,
                  scientific_judgment="requires analysis of the complete fixed evidence",
                  builder=str(builder)))
            write(ROOT/"finalizer_state.json",dict(state="computed_results_ready",epoch=time.time()))
            return
        time.sleep(30)
    write(ROOT/"finalizer_state.json",dict(state="watch_interval_ended",epoch=time.time(),
          workers_still_independent=True,remaining=len(remaining),no_jobs_cancelled=True))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--builder",type=Path,required=True)
    p.add_argument("--wait-hours",type=float,default=48);a=p.parse_args()
    run(a.builder,a.wait_hours)
