"""Drain the training queue, verify all trajectories, score, then open isolated evaluators."""

import fcntl, os, sys, time, subprocess
from concurrent.futures import ThreadPoolExecutor
from .plan import ROOT, manifest, read, write, digest


def invoke(name, module, device=""):
    start = time.time()
    dest = ROOT / "process"
    dest.mkdir(exist_ok=True)
    path = dest / f"{name}_{time.time_ns()}.log"
    with path.open("xb") as log:
        task = [sys.executable, "-u", "-m", "hybrid_tsad.tf_five." + module]
        p = subprocess.run(
            task,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=device),
        )
    print(name, p.returncode, time.time() - start, flush=True)
    write(
        path.with_suffix(".json"),
        dict(
            name=name,
            start=start,
            seconds=time.time() - start,
            status=p.returncode,
            device=device,
        ),
    )
    return p.returncode


def main():
    from .score import freeze, folder, tasks
    from .ledger import seal

    with (ROOT / "pipeline.pid").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not all(
            (ROOT / j["run"] / "done.json").exists() for j in manifest()["v10"]
        ):
            time.sleep(3)
        print("freeze", time.time())
        freeze()
        jobs = list(tasks())
        if not (ROOT / "sealed.json").exists():
            with ThreadPoolExecutor(max_workers=4) as pool:
                checks = list(
                    pool.map(
                        lambda device: invoke("score" + device, "score", device), "0123"
                    )
                )
            missing = [j for j in jobs if not (folder(j) / "done.json").exists()]
            assert not missing, (len(missing), missing[:2], checks)
            print("verify", time.time())
            seal()
        assert read(ROOT / "sealed.json")["trained"] == digest(ROOT / "trained.json")
        print("isolated evaluation", time.time())
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(
                pool.map(
                    lambda name: invoke(name, name),
                    [
                        name
                        for name in ("controlled", "real")
                        if not (ROOT / "release" / (name + ".json")).exists()
                    ],
                )
            )
        assert not any(results), results
        print("complete", time.time())


if __name__ == "__main__":
    main()
