"""Read-only fixed inference benchmark; not imported by formal training."""
import time
SCRIPT_START=time.perf_counter()
import gc,json,hashlib,subprocess
from pathlib import Path
import numpy as np
import torch
from hybrid_tsad.lag_masked.engine import configure,load,model_path
from hybrid_tsad.lag_masked.data import Source,Target,digest,write
from hybrid_tsad.lag_masked.retained_model import RetainedIncrementDetector,state_digest

configure(2025)
parent=model_path(2025,"full")/"selected.pt"
full,cfg=load(parent);full.eval()
new=RetainedIncrementDetector(full).cuda().eval()
src=Source();rows=src.panel("select",1,32)[:4]
panels={"HAI_SOURCE_SELECT":torch.as_tensor(src.windows(1,[r[0] for r in rows],[r[1] for r in rows],"select"),device="cuda")}
target=Target("SWAT")
panels["SWAT_U_FIT"]=target.get(target.plan["u"][0,:4])
before={"source":state_digest(full),"retained":state_digest(new)}
cpu_state=torch.get_rng_state().clone();gpu_state=torch.cuda.get_rng_state().clone()
snapshot=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.used,memory.total,utilization.gpu","--format=csv,noheader"],text=True)
def bytes_state(m):
 return sum(v.numel()*v.element_size() for v in m.state_dict().values())
inputs={k:dict(shape=list(x.shape),sha256=hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()) for k,x in panels.items()}
records=[];zeros=[];memories=[]
with torch.inference_mode():
 for name,x in panels.items():
  a,b=full.score(x),new.score(x)
  torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-5)
  zeros.append(dict(panel=name,max_score_error=float((a-b).abs().max())))
  del a,b
  for _ in range(3):
   full.score(x);new.score(x)
  torch.cuda.synchronize()
  for rep in range(10):
   # Balanced fixed alternating order prevents every source call preceding new.
   functions=(("source_full",full),("retained_zero",new)) if rep%2==0 else (("retained_zero",new),("source_full",full))
   for label,model in functions:
    start_event=torch.cuda.Event(enable_timing=True);end_event=torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize();wall=time.perf_counter()
    start_event.record();value=model.score(x);end_event.record();end_event.synchronize()
    elapsed=time.perf_counter()-wall
    records.append(dict(panel=name,function=label,repeat=rep,windows=len(x),wall_seconds=elapsed,
                        CUDA_event_seconds=start_event.elapsed_time(end_event)/1000))
    del value
 # Separate one-score peak-allocated witnesses with only the corresponding
 # model resident; input panels stay resident and are reported in baseline.
 for label,model,other in (("source_full",full,new),("retained_zero",new,full)):
  other.cpu();gc.collect();torch.cuda.empty_cache();model.cuda().eval()
  for name,x in panels.items():
   torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
   baseline=torch.cuda.memory_allocated();reserved_before=torch.cuda.memory_reserved()
   value=model.score(x);torch.cuda.synchronize()
   peak=torch.cuda.max_memory_allocated()
   memories.append(dict(panel=name,function=label,baseline_allocated_bytes=baseline,
                         peak_allocated_bytes=peak,incremental_peak_bytes=peak-baseline,
                         model_state_bytes=bytes_state(model),reserved_before_bytes=reserved_before,
                         peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                         windows=len(x),other_model_on_CPU=True))
   del value
 full.cuda().eval();new.cuda().eval()
after={"source":state_digest(full),"retained":state_digest(new)}
assert before==after
assert torch.equal(cpu_state,torch.get_rng_state())
assert torch.equal(gpu_state,torch.cuda.get_rng_state())
summary=[]
for name in panels:
 values={}
 for label in ("source_full","retained_zero"):
  a=[r for r in records if r["panel"]==name and r["function"]==label]
  values[label]={key:float(np.median([r[key] for r in a])) for key in ("wall_seconds","CUDA_event_seconds")}
 summary.append(dict(panel=name,source=values["source_full"],retained=values["retained_zero"],
    wall_median_ratio=values["retained_zero"]["wall_seconds"]/values["source_full"]["wall_seconds"],
    CUDA_event_median_ratio=values["retained_zero"]["CUDA_event_seconds"]/values["source_full"]["CUDA_event_seconds"]))
out=dict(scope="Read-only fixed legal source SELECT / target U-FIT batch4; no QUERY or labels",
 seed=2025,parent_checkpoint=str(parent),parent_sha256=digest(parent),parent_selected_step=cfg["step"],
 device="CUDA_VISIBLE_DEVICES=0; A40 physicalGPU0",GPU_snapshot_before=snapshot,
 shared_GPU_contention=True,exclusive_throughput_claim=False,
 warmup_repeats_per_function_per_panel=3,timed_repeats_per_function_per_panel=10,
 timed_order="Source then retained on even repetitions; retained then source on odd",
 score="Original student-embedding endpoint formula; five fixed complementary-mask pairs",
 source_mode="Full source eval",retained_mode="Zero-step retained eval; frozen full teacher+source-initialized base student",
 inference_memory_measurement="PyTorch peak allocated in this process, one corresponding model resident; inputs retained; not device-global usage",
 inputs=inputs,zero_step_scores=zeros,state_before=before,state_after=after,state_unchanged=True,
 CPU_RNG_unchanged=True,CUDA_RNG_unchanged=True,parameter_contract=new.computation_contract(),
 source_state_bytes=bytes_state(full),retained_state_bytes=bytes_state(new),
 timing_records=records,summary=summary,memory_records=memories,
 timed_wall_seconds=sum(r["wall_seconds"] for r in records),script_wall_seconds=time.perf_counter()-SCRIPT_START,
 formal_trajectory_changed=False,new_training=False,background_workers_untouched=True,
 benchmark_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
path=Path("results/lag_masked_retained_increment_v1/inference_overhead.json")
write(path,out)
print(json.dumps({k:out[k] for k in ("zero_step_scores","summary","memory_records","timed_wall_seconds","script_wall_seconds")}),flush=True)

