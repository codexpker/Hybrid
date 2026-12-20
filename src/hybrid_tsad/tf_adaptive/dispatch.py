"""Run post-seal processes automatically after the last score receipt."""

import os, sys, time, subprocess
from .plan import ROOT, OUT, read, write, digest
from .score import tasks, folder


def main():
    jobs = list(tasks())
    while not (ROOT / "sealed.json").exists():
        left = [j for j in jobs if not (folder(j) / "done.json").exists()]
        if left:
            print(len(left), "remaining", time.time(), flush=True)
            time.sleep(30)
            continue
        subprocess.run(
            [sys.executable, "-m", "hybrid_tsad.tf_adaptive.ledger"], check=True
        )
    stamp = digest(ROOT / "sealed.json")
    process = {}
    for name in ("real", "controlled", "attribution", "reproduce"):
        doc = OUT / (name + ".json" if name != "reproduce" else "independent.json")
        if doc.exists():
            assert read(doc)["seal"] == stamp
            continue
        env = os.environ.copy()
        if name == "reproduce":
            env["PYTHONPATH"] = env["INDEPENDENT_SRC"]
        with (ROOT / (name + ".log")).open("ab") as log:
            proc = subprocess.Popen(
                [sys.executable, "-u", "-m", "hybrid_tsad.tf_adaptive." + name],
                env=env,
                stdout=log,
                stderr=log,
            )
            process[name] = (proc, time.time())
    while process:
        for name, (proc, t) in list(process.items()):
            status = proc.poll()
            if status is not None:
                print(name, status, time.time() - t, flush=True)
                write(
                    ROOT / f"process_{name}_{time.time_ns()}.json",
                    dict(name=name, start=t, seconds=time.time() - t, status=status),
                )
                del process[name]
        if process:
            time.sleep(2)
    assert all(
        (OUT / (name + ".json")).exists()
        for name in ("real", "controlled", "attribution", "independent")
    )


if __name__ == "__main__":
    main()
