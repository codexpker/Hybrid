#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="${HYBRID_SRC:-$PWD/src}${PYTHONPATH:+:$PYTHONPATH}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
pkg=hybrid_tsad.native_fraction
case "${1:-all}" in
  attribution|all)
    python -m "$pkg.increment_risk" coherent_full
    python -m "$pkg.increment_support" coherent_full
    ;;
esac
case "${1:-all}" in
  source|all)
    for variant in increment_full increment_joint increment_uniform; do python -m "$pkg.increment_risk" "$variant"; done
    python -c "from $pkg.increment_risk import OUT; from $pkg.coherent_trace import run; run('increment_full',OUT)"
    python -c "from $pkg.increment_risk import OUT; from $pkg.coherent_relation_use import run; run(('increment_full','increment_joint'),OUT)"
    ;;
esac
case "${1:-all}" in
  target|all)
    python -m "$pkg.increment_support" increment_full
    python -c "from $pkg.increment_risk import OUT; from $pkg.coherent_endpoint_check import main; main('increment_full',OUT)"
    ;;
esac
