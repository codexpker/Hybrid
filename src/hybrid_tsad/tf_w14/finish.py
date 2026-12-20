"""Record the historical batch padding correction before rechecking the public cache."""

import time, sys, torch
from .plan import ROOT, read, write, files, SRC, digest
from . import score


def validate():
    initial = read(ROOT / "lock.json")["code"]
    now = files(SRC / n for n in initial)
    assert all(now[n] == initial[n] for n in initial if n != "score.py")
    return dict(
        previous=initial["score.py"],
        current=now["score.py"],
        test=files([SRC / "finish.py", SRC / "replay.py"]),
        reason="Match historical first shard, pad short legacy checks to 2048//channels. No score or tolerance change.",
    )


@torch.no_grad()
def main():
    assert not (ROOT / "seal.json").exists()
    revision = ROOT / "padding.json"
    if sys.argv[1] == "public":
        start = time.time()
        write(revision, dict(stamp=start, change=validate()))
        out = score.public()
        write(
            ROOT / "public.json",
            dict(
                data=out,
                lock=digest(ROOT / "lock.json"),
                revision=digest(revision),
                start=start,
                seconds=time.time() - start,
                peak=torch.cuda.max_memory_allocated(),
            ),
        )
    else:
        assert sys.argv[1] == "seal"
        if revision.exists():
            assert read(revision)["change"] == validate()
            assert read(ROOT / "public.json")["revision"] == digest(revision)
        rep = read(ROOT / "replay.json")
        assert rep["lock"] == digest(ROOT / "lock.json") and rep["local"] == digest(
            ROOT / "local.npz"
        )
        assert rep["code"] == digest(SRC / "replay.py")
        score.seal()
        write(
            ROOT / "complete.json",
            dict(
                stamp=time.time(),
                seal=digest(ROOT / "seal.json"),
                replay=digest(ROOT / "replay.json"),
                evaluation=files([*SRC.glob("*.py"), *SRC.glob("*.cpp")]),
            ),
        )


if __name__ == "__main__":
    main()
