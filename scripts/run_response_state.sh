#!/usr/bin/env bash
# Call from the bound data workspace with the established Python environment.
set -euo pipefail
export PYTHONPATH="${HYBRID_SRC:-$PWD/src}${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
prefix=hybrid_tsad.native_fraction
out=results/receiver_response
mkdir -p "$out"
ids=()
join_all() {
  local status=0 pid
  for pid in "${ids[@]}"; do wait "$pid" || status=1; done
  ids=()
  return "$status"
}
if [[ ${1:-all} == all ]]; then
  python -m "$prefix.response_attribution"
  arms=(response_adaptive response_rolling response_time response_fourier)
  for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$i python -m "$prefix.operating_state" "${arms[$i]}" > "$out/train_${arms[$i]}.log" 2>&1 &
    ids+=("$!")
  done
  join_all
fi
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python -c "from $prefix.operating_eval import main; from $prefix.operating_state import RESPONSE_ARMS; main($i,4,arms=RESPONSE_ARMS)" > "$out/eval_$i.log" 2>&1 &
  ids+=("$!")
done
CUDA_VISIBLE_DEVICES=0 python -c "from $prefix.operating_probe import run; from $prefix.operating_state import RESPONSE_ARMS, RESPONSE_OUT; run(RESPONSE_ARMS,RESPONSE_OUT)" > "$out/probe.log" 2>&1 &
ids+=("$!")
python -c "from $prefix.operating_report import main; from $prefix.operating_state import RESPONSE_OUT; main(True,RESPONSE_OUT)" > "$out/report.log" 2>&1 &
report_pid=$!
if ! join_all; then kill "$report_pid" 2>/dev/null || true; exit 1; fi
wait "$report_pid"
CUDA_VISIBLE_DEVICES=0 python -m "$prefix.response_trajectory"
CUDA_VISIBLE_DEVICES=0 python -m "$prefix.response_checks"
