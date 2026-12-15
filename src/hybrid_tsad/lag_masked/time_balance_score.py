"""Deploy unchanged five-mask scores. Reuse archived U0, S and Z."""

import os
import time
import numpy as np
import torch
from .time_adapt_score import Scorer, dest
from .time_balance import ref, ARMS, read, write, load, digest, JOBS, folder, checkpoint


def bank(d, s, k, t):
    if k in ARMS:
        return folder(d, s, k) / "scores" / (t + ".npz")
    return dest(d, s, "U" if k == "U0" else k, t)


@torch.no_grad()
def run(*, jobs_list=JOBS, folder=folder, checkpoint=checkpoint, bank=bank):
    torch.set_num_threads(1)
    jobs = [(d, s, k, t) for d, s, k in jobs_list for t in ref.members(d)]
    runners = {}
    current = None
    for d, s, k, t in jobs:
        base = folder(d, s, k)
        file = bank(d, s, k, t)
        receipt = file.with_suffix(".json")
        if receipt.exists():
            continue
        if not (base / "done.json").exists():
            continue
        file.parent.mkdir(parents=True, exist_ok=True)
        lock = file.with_suffix(".claim")
        try:
            lock.touch(exist_ok=False)
        except FileExistsError:
            continue
        if receipt.exists():
            lock.unlink()
            continue
        write(lock, dict(start=time.time(), gpu=os.environ["CUDA_VISIBLE_DEVICES"]))
        start = time.monotonic()
        info = read(ref.INPUT / t / "identity.json")
        c = info["channels"]
        if current != (d, s, k):
            path = checkpoint(d, s, k)
            sha = digest(path)
            assert sha == read(base / "done.json")["checkpoint"]
            m, state = load(path)
            assert m.cell == "C" and state["step"] == 2000
            if c not in runners:
                runners[c] = Scorer(m, c)
            else:
                runners[c].m.load_state_dict(m.state_dict())
            runner = runners[c]
            current = (d, s, k)
        assert info["numeric"] == digest(ref.INPUT / t / "numeric.npy")
        x = torch.as_tensor(
            np.load(ref.INPUT / t / "numeric.npy"), device="cuda", dtype=torch.float32
        )
        a, b = info["panels"]["query"]
        data, error = runner(x, np.arange(a, b) - info["origin"], True)
        # Fast-path validation on the actual loaded checkpoint, independent of graph state.
        raw = (
            x[a - info["origin"] - 191 : a - info["origin"] + 4]
            .unfold(0, 192, 1)
            .transpose(1, 2)
        )
        np.testing.assert_allclose(
            m.score(raw).cpu().numpy(), data[:4, 0], atol=2e-5, rtol=2e-5
        )
        np.savez(file, values=data)
        row = dict(
            domain=d,
            task=t,
            seed=s,
            stage=k,
            start=a,
            stop=b,
            n=b - a,
            model=sha,
            input=info["numeric"],
            sha=digest(file),
            error=error,
            seconds=time.monotonic() - start,
        )
        write(receipt, row)
        print(d, s, k, t, b - a, row["seconds"], flush=True)
        lock.unlink()


if __name__ == "__main__":
    run()
