"""Use spare cards for already available parent diagnostics while remaining readers finish."""

import sys
from .plan import ROOT, PARENTS
from .queue import worker

if __name__ == "__main__":
    gpu, k = sys.argv[1:]
    for stage in ("dev", "probe"):
        for p in PARENTS:
            key = f"{stage}/{p}/{k}"
            if not (ROOT / key / "done.json").exists():
                print(key, flush=True)
                assert worker(gpu, stage, {"run": key}) == 0
