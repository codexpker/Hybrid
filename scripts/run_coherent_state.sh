#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="${HYBRID_SRC:-$PWD/src}${PYTHONPATH:+:$PYTHONPATH}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
package=hybrid_tsad.native_fraction
out=results/receiver_coherent
mkdir -p "$out"
pids=()
join_jobs() {
  local rc=0 pid
  for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
  pids=()
  return "$rc"
}
if [[ ${1:-all} == all ]]; then
  python -m "$package.coherent_trace" response_adaptive
  python -m "$package.coherent_account" response_adaptive
  python -m "$package.coherent_checks" 2025 random
  for spec in 0:coherent_full:coherent_role_prec 1:coherent_origin:coherent_time_prec 2:coherent_forced 3:coherent_time_repr; do
    IFS=: read -ra job <<< "$spec"
    CUDA_VISIBLE_DEVICES=${job[0]} python -m "$package.operating_state" "${job[@]:1}" > "$out/source_${job[0]}.log" 2>&1 &
    pids+=("$!")
  done
  join_jobs
fi
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python -c "from $package.operating_state import COHERENT_ARMS; from $package.operating_eval import main; main($i,4,arms=COHERENT_ARMS)" > "$out/eval_$i.log" 2>&1 &
  pids+=("$!")
done
CUDA_VISIBLE_DEVICES=3 python -c "from $package.operating_state import COHERENT_ARMS,COHERENT_OUT; from $package.operating_probe import run; run(COHERENT_ARMS,COHERENT_OUT)" > "$out/probe.log" 2>&1 &
pids+=("$!")
python -c "from $package.operating_report import main; from $package.operating_state import COHERENT_OUT; main(True,COHERENT_OUT,576)" > "$out/report.log" 2>&1 &
metrics=$!
if ! join_jobs; then kill "$metrics" 2>/dev/null || true; exit 1; fi
wait "$metrics"
CUDA_VISIBLE_DEVICES=1 python -m "$package.coherent_endpoint_check"
CUDA_VISIBLE_DEVICES=1 python -m "$package.coherent_relation_use"
CUDA_VISIBLE_DEVICES=0 python -m "$package.coherent_trace" coherent_full
CUDA_VISIBLE_DEVICES=0 python -m "$package.coherent_account" coherent_full
CUDA_VISIBLE_DEVICES=0 python -m "$package.coherent_normal"
for seed in 2025 2026 2027; do
  CUDA_VISIBLE_DEVICES=0 python -m "$package.coherent_checks" "$seed" source
done
