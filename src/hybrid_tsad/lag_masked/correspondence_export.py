"""Assemble a private inference-only archive (no raw sensor files or dataset imports)."""

import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from hashlib import sha256
import json
import torch


def export(root):
    here = Path(__file__).parent
    models = root / "models"
    models.mkdir(exist_ok=True)
    manifest = []
    with ZipFile(root / "Inference.zip", "w", compression=ZIP_DEFLATED) as archive:
        for name in (
            "__init__",
            "correspondence_predict",
            "model",
            "innovation_model",
            "guided_model",
        ):
            archive.write(
                here / (name + ".py"), "src/hybrid_tsad/lag_masked/" + name + ".py"
            )
        for p in sorted((here / "vendor").iterdir()):
            if p.is_file() and p.suffix != ".pyc":
                archive.write(p, "src/hybrid_tsad/lag_masked/vendor/" + p.name)
        for tag in [
            "Z",
            "BaseS",
            "BaseU",
            "RelationS",
            "RelationU",
            "GenericS",
            "GenericU",
            "SynZ",
            "SynBase",
            "SynRelation",
        ]:
            original = root / tag / "final.pt"
            check = json.loads((root / "holdout" / (tag + ".json")).read_text())
            assert sha256(original.read_bytes()).hexdigest() == check["model"]
            ck = torch.load(original, map_location="cpu", weights_only=True)
            target = models / (tag + ".pt")
            torch.save(
                dict(
                    model=ck["model"],
                    model_type="innovation_D",
                    tag=tag,
                    source=check["model"],
                ),
                target,
            )
            archive.write(target, "models/" + target.name)
            manifest.append(
                dict(
                    tag=tag,
                    checkpoint=check["model"],
                    inference=sha256(target.read_bytes()).hexdigest(),
                )
            )
        archive.writestr("weights.json", json.dumps(manifest, indent=2))
        archive.writestr(
            "README.md",
            """# D deployment
Private research copy. Use the original channel order and scaling. In the extracted folder set PYTHONPATH=src and install torch, torch-frft, numpy and dependencies listed in vendor. Example for already standardized [N,192,C] windows

    python -m hybrid_tsad.lag_masked.correspondence_predict infer models/RelationU.pt windows.npy scores.npy cpu

Columns are the unchanged official score, own pure absolute residual, joint pure absolute residual. Publish at the last sample only. Z is the real D initialization. S is source continuation, U includes PSM adaptation. Syn models belong only to synthetic experiments. There is no built-in transferable alarm threshold.
""",
        )
    with ZipFile(root / "Inference.zip", "a", compression=ZIP_DEFLATED) as archive:
        archive.writestr(
            "MANIFEST.sha256",
            "".join(
                sha256(archive.read(n)).hexdigest() + "  " + n + "\n"
                for n in archive.namelist()
            ),
        )
    (root / "weights.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    export(Path(sys.argv[1]))
