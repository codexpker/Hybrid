#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="${HYBRID_SRC:-$PWD/src}${PYTHONPATH:+:$PYTHONPATH}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
pkg=hybrid_tsad.native_fraction
out=results/receiver_response_gap
mkdir -p "$out"
stage=${1:-all}
join_all(){
  local p rc=0
  for p in "${jobs[@]}"; do wait "$p" || rc=1; done
  jobs=()
  return "$rc"
}
jobs=()
if [[ $stage == attribution || $stage == all ]]; then
  for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$i python -m "$pkg.detection_gap" "$i" >"$out/gap_$i.log" 2>&1 & jobs+=("$!"); done
  join_all
  python -m "$pkg.detection_gap" support
  python -c "from pathlib import Path;import pandas as p;d=Path('$out');fs=sorted((d/'attribution').glob('*.csv'));assert len(fs)==90;p.concat(map(p.read_csv,fs)).to_csv(d/'same_weight_effects.csv',index=False)"
fi
if [[ $stage == fit || $stage == all ]]; then
  arms=(envelope_full envelope_uncapped envelope_time_repr envelope_time_prec)
  for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$i python -m "$pkg.response_envelope" "${arms[$i]}" >"$out/fit_$i.log" 2>&1 & jobs+=("$!"); done
  join_all
  python -m "$pkg.envelope_evaluation" check
  python -c "import json;from pathlib import Path;d=Path('$out');(d/'random_source_fits.json').write_text(json.dumps([json.loads(f.read_text()) for f in sorted((d/'models').glob('*/random.json'))],indent=2))"
fi
if [[ $stage == evaluate || $stage == all ]]; then
  for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$i python -m "$pkg.envelope_evaluation" "$i" >"$out/eval_$i.log" 2>&1 & jobs+=("$!"); done
  CUDA_VISIBLE_DEVICES=3 python -c "from $pkg.response_envelope import ARMS,OUT;from $pkg.operating_probe import run;run(ARMS,OUT);run(ARMS,OUT/'independent',source_out=OUT,record_seed=782849,platform_seed=782851)" >"$out/probe.log" 2>&1 & jobs+=("$!")
  join_all
  python -c "from $pkg.response_envelope import OUT;from $pkg.operating_report import main;main(False,OUT,396)"
fi
if [[ $stage == diagnostics || $stage == all ]]; then
  for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$i python -m "$pkg.envelope_exposure" "$i" >"$out/exposure_$i.log" 2>&1 & jobs+=("$!"); done
  join_all
  python -c "from pathlib import Path;import pandas as p;d=Path('$out');fs=sorted((d/'exposure').glob('*.csv'));assert len(fs)==90;p.concat(map(p.read_csv,fs)).to_csv(d/'receiver_membership.csv.gz',index=False)"
  python -m "$pkg.envelope_source_audit"
  python -c "from $pkg.response_envelope import OUT;from $pkg.coherent_endpoint_check import main;main('envelope_full',OUT)"
fi
