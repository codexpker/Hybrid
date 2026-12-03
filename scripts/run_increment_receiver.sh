#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="${HYBRID_SRC:-$PWD/src}${PYTHONPATH:+:$PYTHONPATH}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
pkg=hybrid_tsad.native_fraction
out=results/receiver_increment
mkdir -p "$out"
phase=${1:-all}
jobs=()
join() {
  local rc=0 p
  for p in "${jobs[@]}"; do wait "$p" || rc=1; done
  jobs=()
  return "$rc"
}
if [[ $phase == source || $phase == all ]]; then
  python -m "$pkg.increment_check"
  for spec in 0:increment_full:increment_time_prec 1:increment_uniform 2:increment_joint 3:increment_time_repr; do
    IFS=: read -ra group <<< "$spec"
    CUDA_VISIBLE_DEVICES=${group[0]} python -m "$pkg.operating_state" "${group[@]:1}" > "$out/source_${group[0]}.log" 2>&1 &
    jobs+=("$!")
  done
  join
fi
if [[ $phase == evaluate || $phase == all ]]; then
  for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$i python -c "from $pkg.increment_model import ARMS; from $pkg.operating_eval import main; main($i,4,arms=ARMS)" > "$out/eval_$i.log" 2>&1 &
    jobs+=("$!")
  done
  CUDA_VISIBLE_DEVICES=2 python -c "from $pkg.increment_model import ARMS; from $pkg.operating_state import output_root; from $pkg.operating_probe import run; run(ARMS,output_root(ARMS[0]))" > "$out/probe.log" 2>&1 &
  jobs+=("$!")
  python -c "from $pkg.operating_report import main; from pathlib import Path; main(True,Path('$out'),486)" > "$out/report.log" 2>&1 &
  pid=$!
  if ! join; then kill "$pid" 2>/dev/null || true; exit 1; fi
  # A failed asynchronous metric worker can be resumed from sealed per-bank rows.
  if ! wait "$pid"; then
    python -c "from $pkg.operating_report import main; from pathlib import Path; main(False,Path('$out'),486)"
  fi
fi
