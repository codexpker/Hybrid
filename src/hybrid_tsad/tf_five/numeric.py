"""Read fixed input coordinates. No legacy Target, eligibility filter or label columns."""

import numpy as np
import pandas as pd
from ..lag_masked.data import INPUT, tasks, gather
from ..lag_masked.fusion_normal import SK, RAW
from .plan import read, digest, sha


def records():
    for name in tasks():
        info = read(INPUT / name / "identity.json")
        a, b = info["panels"]["public"]
        origin = info["origin"]
        yield name, [max(a, origin + 191), b], origin, info["numeric"], name
    hashes = (
        pd.read_csv(SK / "files.csv", usecols=["file", "sha256_lf"])
        .set_index("file")
        .sha256_lf
    )
    for r in pd.read_csv(
        SK / "segments.csv", usecols=["file", "start", "stop", "segment"]
    ).itertuples():
        if r.stop - r.start >= 192:
            yield (
                f"sk_{r.segment}",
                [int(r.start + 191), int(r.stop)],
                0,
                hashes[r.file],
                r.file,
            )


def numeric(name, origin, stamp, file):
    if name.startswith("sk_"):
        f = pd.read_csv(SK / "scaling.csv", index_col=0)
        path = RAW / file
        assert sha(path.read_bytes().replace(b"\r\n", b"\n")) == stamp
        a = (
            (pd.read_csv(path, sep=";", usecols=list(f.index))[f.index] - f["mean"])
            / f["std"]
        ).to_numpy(np.float32)
    else:
        path = INPUT / name / "numeric.npy"
        assert digest(path) == stamp
        a = np.load(path, mmap_mode="r")
    return lambda ends: gather(a, np.asarray(ends) - origin).mT.contiguous()
