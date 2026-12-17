"""Offline-capable IEEE manuscript build. Never invokes models or fetches results."""

import argparse
from pathlib import Path
import subprocess
import sys
import re
import fitz
import hashlib

base = Path(__file__).resolve().parent
out = base / "build"


def run(*args):
    subprocess.run(args, cwd=base, check=True)


def verify():
    report = []
    for k in ("main", "supplement"):
        log = (out / (k + ".log")).read_text("utf8", errors="replace")
        bad = re.findall(
            r"^.*(?:^! |Overfull|LaTeX Warning:|Missing character:|undefined references|undefined citations|multiply defined).*$",
            log,
            re.M,
        )
        assert not bad, bad
        doc = fitz.open(out / (k + ".pdf"))
        txt = "\n".join(p.get_text() for p in doc)
        assert all(x not in txt for x in ["??", "[VERIFY]", "TODO", "\ufffd"])
        fonts = {t[0] for p in doc for t in p.get_fonts(full=True)}
        assert all(doc.extract_font(t)[3] for t in fonts)
        lines = []
        for page in doc:
            assert len(page.get_text()) > 1200
            assert not page.get_images()
            for link in page.get_links():
                if link.get("kind") == fitz.LINK_GOTO:
                    assert 0 <= link["page"] < len(doc)
            raster = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5))
            lines.append(hashlib.sha256(raster.samples).hexdigest())
        report.append(
            f"{k}: {len(doc)} pages, {len(fonts)} embedded fonts, {log.count('Underfull')} loose boxes, no overfull boxes or unresolved references."
        )
        report.append(f"Text SHA256 {hashlib.sha256(txt.encode()).hexdigest()}")
        report.extend(f"p{i + 1} {z}" for i, z in enumerate(lines))
        print(report[-len(doc) - 2])
    bbl = (out / "main.bbl").read_text("utf8")
    cited = {
        t
        for p in (base / "sections").glob("*.tex")
        for keys in re.findall(r"\\cite\{([^}]+)\}", p.read_text("utf8"))
        for t in keys.split(",")
    }
    assert (
        cited
        == set(re.findall(r"\\bibitem\{([^}]+)\}", bbl))
        == set(
            re.findall(r"@\w+\{([^,]+)", (base / "references.bib").read_text("utf8"))
        )
    )
    report.append(f"{len(cited)} cited bibliography items, no unused or missing keys.")
    (out / "verification.txt").write_bytes(("\n".join(report) + "\n").encode())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--tex-only", action="store_true")
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    out.mkdir(exist_ok=True)
    if not args.tex_only:
        for name in ["tables.py", "figures.py"]:
            run(sys.executable, "-B", name)
    for stem in ("main", "supplement"):
        run(
            "tectonic",
            *(["--only-cached"] if args.offline else []),
            "--keep-logs",
            "--keep-intermediates",
            "--reruns",
            "3",
            "--outdir",
            "build",
            stem + ".tex",
        )
    verify()
