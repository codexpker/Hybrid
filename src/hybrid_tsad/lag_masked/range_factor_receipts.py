"""Export small reproducibility records from the locked two-factor comparison."""
import pandas as pd

from .range_norm import SYNC, SYNC_JOBS, SyncRun, tasks, read, digest


def receipts():
    history, scores = [], []
    for seed, arm in SYNC_JOBS:
        run = SyncRun(seed)
        path = run.endpoint(arm, "source")
        for point in read(path/"curve.json"):
            history.append(dict(seed=seed, arm=arm, **point))
        for task in tasks():
            bank = run.bank(arm, task, "Z")
            r = read(bank/"receipt.json")
            assert r["window"] == 192 and r["mask_pairs"] == 5
            assert r["available"] == "window endpoint only" and not r["intervention"]
            assert r["bank"] == digest(bank/"scores.npz")
            scores.append(dict(seed=seed,arm=arm,task=task,bank=r["bank"],seconds=r["seconds"],
                               checkpoint=r["parent"],code=r["code"]))
    assert len(history)==63 and len(scores)==90
    pd.DataFrame(history).to_csv(SYNC/"curves.csv", index=False)
    pd.DataFrame(scores).to_csv(SYNC/"scoring.csv", index=False)


if __name__ == "__main__":
    receipts()
