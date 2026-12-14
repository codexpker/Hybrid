"""Package the seven D states per seed for independent inference on standardized windows."""

from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile, ZIP_DEFLATED
import json
import sys
import torch


def export(root, old):
    here = Path(__file__).parent
    output = root / "Inference.zip"
    manifests = []
    rows = json.loads((root / "models.json").read_text())
    assert len(set((r["seed"], r["tag"]) for r in rows)) == 21
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as z:
        for name in [
            "__init__",
            "model",
            "innovation_model",
            "guided_model",
            "correspondence_predict",
        ]:
            z.write(here / (name + ".py"), "src/hybrid_tsad/lag_masked/" + name + ".py")
        for file in sorted((here / "vendor").iterdir()):
            if file.is_file() and file.suffix != ".pyc":
                z.write(file, "src/hybrid_tsad/lag_masked/vendor/" + file.name)
        for job in rows:
            tag, seed = job["tag"], job["seed"]
            if seed == 2025:
                ck = old / tag / "final.pt"
            else:
                ck = (
                    root
                    / str(seed)
                    / tag
                    / ("selected.pt" if tag == "Z" else "final.pt")
                )
            assert sha256(ck.read_bytes()).hexdigest() == job["checkpoint"]
            data = torch.load(ck, map_location="cpu", weights_only=True)
            assert data["step"] == job["step"] and data["model_type"] == "innovation_D"
            path = Path("models") / str(seed) / (tag + ".pt")
            out = root / path
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                dict(
                    model_type=data["model_type"],
                    tag=tag,
                    seed=seed,
                    source=job["checkpoint"],
                    model=data["model"],
                ),
                out,
            )
            z.write(out, path.as_posix())
            manifests.append(
                dict(
                    seed=seed,
                    tag=tag,
                    training=job["checkpoint"],
                    weights=sha256(out.read_bytes()).hexdigest(),
                )
            )
        doc = json.dumps(manifests, indent=2) + "\n"
        (root / "weights.json").write_text(doc)
        z.writestr("weights.json", doc)
        z.writestr(
            "README.md",
            """# D objective comparison · private inference archive

Use the historical normalization and channel order. The input is a finite [N,192,C] array. Set PYTHONPATH to the extracted src directory. With Python, torch, torch-frft and NumPy installed, run

    python -m hybrid_tsad.lag_masked.correspondence_predict infer models/2026/BaseU.pt windows.npy scores.npy cpu

Use the first column as the formal score at the window end. The last two columns are own and joint absolute residual diagnostics. All columns use the fixed five mask pairs. Z is selected on normal source validation. S is a fixed source continuation. U has the additional PSM adaptation stream. Each seed is an independent model, with no averaging of scores across seeds. Do not infer calibrated target alarm rates from ranks alone.
""",
        )
    with ZipFile(output, "a", compression=ZIP_DEFLATED) as z:
        z.writestr(
            "MANIFEST.sha256",
            "".join(
                sha256(z.read(n)).hexdigest() + "  " + n + "\n" for n in z.namelist()
            ),
        )


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
