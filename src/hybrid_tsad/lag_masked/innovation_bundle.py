"""Build a private inference zip with bound operating points, without real observations."""

import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from hashlib import sha256
import tarfile


def package(assets, docs):
    base = Path(__file__).parent
    with ZipFile(assets / "Inference.zip", "w", compression=ZIP_DEFLATED) as z:
        for name in (
            "innovation_model",
            "innovation_predict",
            "model",
            "guided_score",
            "guided_model",
            "weak_readout",
            "interval_relation",
            "interval_relation_readout",
            "interval_relation_bank",
            "__init__",
        ):
            z.write(base / (name + ".py"), "src/hybrid_tsad/lag_masked/" + name + ".py")
        for file in (base / "vendor").glob("*"):
            if file.is_file():
                z.write(file, "src/hybrid_tsad/lag_masked/vendor/" + file.name)
        for path in docs.glob("*"):
            if path.is_file():
                z.write(path, "report/" + path.name)
        for cell in "ABCD":
            for mode in "ZSU" if cell == "D" else "Z":
                endpoint = {
                    "Z": "source/selected.pt",
                    "S": "S/final.pt",
                    "U": "U_PSM/final.pt",
                }[mode]
                z.write(
                    assets / "real" / cell / endpoint, "models/" + cell + mode + ".pt"
                )
                z.write(
                    assets / "banks" / cell / mode / "source.pt",
                    "models/" + cell + mode + "_cal.pt",
                )
        with tarfile.open(assets / "syn.tgz", "r:gz") as archive:
            for cell in "ABCD":
                for name, suffix in [
                    (f"syn/{cell}/2025/selected.pt", ""),
                    (f"mechanism/{cell}2025/bound.pt", "_cal"),
                ]:
                    z.writestr(
                        f"models/{cell}synthetic{suffix}.pt",
                        archive.extractfile(name).read(),
                    )
        z.writestr(
            "RUN.md",
            """# Masked prediction beyond self-history

Private inference distribution. Use NumPy, PyTorch and torch-frft. Only load trusted checkpoints.
Supply finite float32 arrays [batch,192,channels], using the original preprocessing.
Run from the extracted directory with PYTHONPATH=src (PowerShell $env:PYTHONPATH='src').

    python -m hybrid_tsad.lag_masked.innovation_predict windows.npy models/DZ.pt models/DZ_cal.pt scores.npz

For PSM transfer use DS or DU. For synthetic normal continuation use Dsynthetic with --cell D.
Use the matching pair of weights and calibration every time. See report/README.md for axes.
The first score is official. The last is the diagnostic interval readout. The bundled thresholds
do not guarantee a particular alarm rate in another population.
""",
        )
    with ZipFile(assets / "Inference.zip", "a", compression=ZIP_DEFLATED) as z:
        z.writestr(
            "MANIFEST.sha256",
            "".join(
                sha256(z.read(n)).hexdigest() + "  " + n + "\n" for n in z.namelist()
            ),
        )


if __name__ == "__main__":
    package(*map(Path, sys.argv[1:]))
