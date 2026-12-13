"""Create editable documents for author review. Never put declarations in anonymous files."""
import argparse
import re
import shutil
import zipfile
from pathlib import Path

from docx import Document
from docx.shared import Pt, Mm, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

NAMES = ["Cover-letter", "Highlights", "CRediT", "Competing-interests", "Funding",
         "Data-availability", "Code-availability", "AI-disclosure", "Title-page", "Supplement-guide"]
INK, TEAL, MUTED = ("142F48", "106960", "485F6F")


def font(r, size, color, bold=False, face="Calibri"):
    r.font.name, r.font.size = face, Pt(size)
    r.font.color.rgb = RGBColor.from_string(color)
    r.bold = bold


def build(text, folder):
    blocks = re.split(r"^# ", text, flags=re.M)[1:]
    if len(blocks) != len(NAMES):
        raise ValueError("attachment count")
    folder.mkdir(parents=True, exist_ok=False)
    for i, (block, name) in enumerate(zip(blocks, NAMES), 1):
        title, body = block.strip().split("\n", 1)
        d = Document()
        prop = d.core_properties
        prop.author = prop.last_modified_by = prop.comments = ""
        prop.title = title
        section = d.sections[0]
        section.page_width, section.page_height = Mm(210), Mm(297)
        section.left_margin = section.right_margin = Mm(24)
        section.top_margin, section.bottom_margin = Mm(25), Mm(23)
        normal = d.styles["Normal"]
        normal.font.name = "Calibri"
        normal.font.size = Pt(11.5)
        normal.paragraph_format.line_spacing = 1.16
        normal.paragraph_format.space_after = Pt(8)
        h = section.header.paragraphs[0]
        font(h.add_run("MULTIVARIATE ANOMALY DETECTION"), 9, TEAL, True)
        edge = OxmlElement("w:pBdr")
        line = OxmlElement("w:bottom")
        for k, v in {"val": "single", "sz": "7", "space": "5", "color": TEAL}.items():
            line.set(qn("w:" + k), v)
        edge.append(line)
        h._p.get_or_add_pPr().append(edge)
        foot = section.footer.paragraphs[0]
        if i not in (2, 10):
            font(foot.add_run("AUTHOR COPY     /     Confirm and remove instructions before submission."), 9, MUTED)
        font(d.add_paragraph(style="Title").add_run(title), 24, INK, True, "Cambria")
        for line in body.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("## "):
                p = d.add_heading(level=2)
                p.paragraph_format.space_before = Pt(10)
                p.paragraph_format.space_after = Pt(5)
                font(p.add_run(line[3:]), 14, TEAL, True)
                continue
            bullet = line.startswith("- ")
            if bullet:
                line = line[2:]
                if i == 2 and len(line) > 85:
                    raise ValueError(line)
            p = d.add_paragraph(style="List Bullet" if bullet else "Normal")
            if i == 2:
                p.paragraph_format.space_after = Pt(16)
            for part in re.split(r"(\[[^\]]*\])", line):
                emphasis = i in (9, 10) and line.startswith("Masked Cross")
                font(p.add_run(part), 15 if emphasis else 11.5,
                     TEAL if part.startswith("[") else INK, emphasis,
                     "Cambria" if emphasis or i == 1 else "Calibri")
        d.save(folder / f"{i:02}-{name}.docx")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    root = Path(__file__).resolve().parent
    folder = parser.parse_args().destination.resolve()
    build((root / "Attachments.md").read_text(encoding="utf8"), folder / "Forms")
    for file in ("Attachments.md", "CHECKLIST.md", "JOURNALS.md", "RELEASE.md"):
        shutil.copyfile(root / file, folder / file)
    summary = (root / "README.md").read_text(encoding="utf8").split("## 独立目录与重建")[0]
    summary = re.sub(r"\[([^]]+)\]\(\.\./[^)]+\)", r"\1", summary)
    (folder / "Contents.md").write_text(summary, encoding="utf8")
    with zipfile.ZipFile(folder.with_suffix(".zip"), "x", zipfile.ZIP_DEFLATED) as files:
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                files.write(p, p.relative_to(folder).as_posix())
