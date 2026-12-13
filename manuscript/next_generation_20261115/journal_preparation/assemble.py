"""Assemble a local, unsubmitted proof from a conservative allowlist. No model imports."""
import argparse
import csv
import hashlib
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import fitz
from PIL import Image

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
SOURCE = BASE / "submission"
DATA = BASE.parents[1] / "docs/experiments/lag_masked/range_restoration"
CREDIT = "iTrust, Centre for Research in Cyber Security, Singapore University of Technology and Design"
SENSITIVE = re.compile(
    r"(?i)\b[a-z]:[\\/]|/(home|mnt|root|srv|users|opt)/|"
    r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])|"
    r"[\w+.-]+@[\w.-]+\.\w+|(?:github_pat_|ghp_)[\w-]{20,}|"
    r"BEGIN [A-Z ]*PRIVATE KEY|codexpker|hybrid_tsad|seal_detection_project|"
    r"hybrid_history_delivery|ssh://|file://|(?:token|password)\s*[=:]|[0-9a-f]{40,}"
)
ARMS = dict(A="MMA", B="Additive read", C="Proposed", D="Time", E="Fourier",
            F="Self only", G="Zero lag", group_mean="Group mean", l2="L2",
            layer_norm="LayerNorm")


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def scan(path):
    if path.suffix == ".pdf":
        with fitz.open(path) as doc:
            require(not doc.metadata.get("author") and not doc.embfile_count(), path.name)
            raw = str(doc.metadata) + str(doc.get_xml_metadata())
            for page in doc:
                raw += page.get_text()
                for entry in page.get_links():
                    require(not entry.get("file"), path.name)
                    raw += entry.get("uri", "")
    elif path.suffix == ".png":
        with Image.open(path) as image:
            require(set(image.info) <= {"Software", "dpi"}, path.name)
            raw = str(image.info)
    else:
        require(path.suffix in {".bib", ".tex", ".md", ".csv", ".py"}, path.name)
        raw = path.read_text(encoding="utf8")
    # Public upstream DCFAD source revision cited in Related Work.
    raw = raw.replace("69df7cf59dd4fcabbfdc46b3b5d491068c8a6c2a", "")
    require(not SENSITIVE.search(raw), f"manual inspection needed in {path.name}")


def zip_tree(directory, dest):
    with zipfile.ZipFile(dest, "x", zipfile.ZIP_DEFLATED) as out:
        for p in sorted(directory.rglob("*")):
            if p.is_file():
                scan(p)
                out.write(p, p.relative_to(directory).as_posix())


def compile_tex(folder, name, dest, pages):
    subprocess.run(["tectonic", "--keep-logs", name + ".tex"], cwd=folder, check=True)
    log = (folder / (name + ".log")).read_text(encoding="utf8")
    require(not re.search(r"undefined references|LaTeX Warning: (Reference|Citation)|"
                          r"Missing character:|Overfull \\[hv]box", log), name)
    pdf = folder / (name + ".pdf")
    with fitz.open(pdf) as doc:
        require(len(doc) == pages and all("??" not in p.get_text() for p in doc), name)
    if name == "main":
        with fitz.open(SOURCE / "main.pdf") as old, fitz.open(pdf) as new:
            def normalized(d):
                txt = "".join(p.get_text() for p in d)
                return re.sub(r"[\s\u00ad]+", "", txt)
            require(normalized(new) == normalized(old).replace(
                "iTrust,SingaporeUniversityofTechnologyandDesign.n.d.",
                CREDIT.replace(" ", "") + ".n.d."), "unexpected manuscript text change")
    scan(pdf)
    shutil.move(pdf, dest)
    (folder / (name + ".log")).unlink()


def write_csv(src, dest, fields=None):
    with src.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if fields is None:
            fields = [x for x in reader.fieldnames if x not in
                      {"start", "stop", "checkpoint", "adam_second_moment"}]
        with dest.open("x", encoding="utf8", newline="") as g:
            writer = csv.DictWriter(g, fields, lineterminator="\n")
            writer.writeheader()
            for row in reader:
                out = {k: row[k] for k in fields}
                for k in ("arm", "model"):
                    if k in out:
                        out[k] = ARMS.get(out[k], out[k])
                for k in ("contrast", "estimate"):
                    if k in out:
                        out[k] = re.sub(r"\b[AC]\b", lambda m: ARMS[m[0]], out[k])
                writer.writerow(out)


def supplements(folder, pdf):
    with fitz.open(pdf) as doc, fitz.open() as app:
        require("Appendix A." in doc[15].get_text(), "appendix pagination")
        app.insert_pdf(doc, from_page=15, links=False)
        app.save(folder / "Appendices.pdf", garbage=4, deflate=True)
    for table in ("1", "2", "3", "B1", "B2"):
        write_csv(DATA / f"factorial/tables/table{table}_long.csv", folder / f"Table{table}.csv",
                  "panel domain method setting initialization context availability training_seeds entities AP ROC_AUC VUS_PR VUS_ROC AP_sd ROC_AUC_sd VUS_PR_sd VUS_ROC_sd".split())
    for name, src in {
        "FrozenTransfer": "factorial/skab/summary",
        "FactorialRuns": "factorial/run",
        "FactorialDevices": "factorial/device_run",
        "BalancedTiming": "propagation_timing/sealed/summary",
        "Mechanisms": "u_repeats/tables/table3_mechanisms",
        "MixedEffects": "u_repeats/tables/table2_original_effects_entity_seed_pairs",
        "EventEffects": "paper_completion/fewshot_pairs",
        "EventConcentration": "paper_completion/fewshot_concentration",
        "ScaleControls": "normalization/paired_run",
        "OrderEffects": "global_order/device_run",
        "OrderSummary": "global_order/summary",
        "OrderVariation": "global_order/distribution",
        "ScalarOrder": "global_order/orders",
    }.items():
        write_csv(DATA / (src + ".csv"), folder / (name + ".csv"))
    for name, src in [("PairedRuns", "paired_runs"), ("PairedDevices", "paired_devices"),
                      ("Sensitivity", "Leave-one-out")]:
        write_csv(BASE / f"evidence/{src}.csv", folder / f"{name}.csv")
    for tag in ("A", "C", "TimeRadar", "LEFT"):
        write_csv(DATA / f"normalization/efficiency_{tag}.csv",
                  folder / ("Cost" + ARMS.get(tag, tag) + ".csv"))
    for name in ("Supplement.md", "check_tables.py"):
        shutil.copyfile(HERE / name, folder / name)
    subprocess.run([sys.executable, "check_tables.py"], check=True, cwd=folder)


def check_printed(folder, proj):
    """Compare each numeric row in the typeset main tables to its source cells."""
    from statistics import mean

    def records(name):
        with (folder / (name + ".csv")).open(encoding="utf8", newline="") as f:
            return list(csv.DictReader(f))

    def one(data, **keys):
        found = [row for row in data if all(row[k] == v for k, v in keys.items())]
        require(len(found) == 1, keys)
        return found[0]

    def four(row):
        return [row[k] for k in ("AP", "ROC_AUC", "VUS_PR", "VUS_ROC")]

    def block(rows, **keys):
        return sum([four(one(rows, domain=d, **keys)) for d in ("PSM", "SWaT", "SMD")], [])

    def verify(number, expected):
        tex = (proj / f"tables/table{number}.tex").read_text(encoding="utf8")
        printed = [re.findall(r"\d\.\d{4}", line) for line in tex.splitlines()
                   if "&" in line and re.search(r"\d\.\d{4}", line)]
        want = [[f"{float(x):.4f}" for x in line] for line in expected]
        require(len(printed) == len(want), (number, len(printed), len(want)))
        for idx, (lhs, rhs) in enumerate(zip(printed, want)):
            require(lhs == rhs, (number, idx, lhs, rhs))
        print("Table", number, sum(map(len, printed)), "printed values checked")

    methods = ("MMA", "Ours")
    public = records("Table1")
    expected = [block(public, method=m) for m in
                ("DADA", "TimeRCD", "TimeRadar", "PCA", "GDN", "TranAD", "Anomaly Transformer", "LEFT")]
    for panel, init in (("Frozen after shared normal-source training", "Source"),
                        ("Target-only normal training", "Random"),
                        ("Target-only normal training", "Source")):
        expected.extend(block(public, panel=panel, method=m, initialization=init) for m in methods)
    expected.extend(block(public, panel="CATCH coverage intersection", method=m) for m in ("CATCH", "Ours"))
    expected.extend(four(one(records("FrozenTransfer"), estimate=x)) for x in ("MMA", "sync_time", "Proposed"))
    verify(1, expected)

    query = records("Table2")
    expected = []
    for setting, init in (("Z", "Source"), ("S", "Source"), ("U", "Source"),
                          ("N", "Source"), ("N", "Random"), ("Support", "Source"),
                          ("F", "Source"), ("F", "Random")):
        panel = ("Mixed target learning" if setting in ("Z", "S", "U") else
                 "Target-only normal training" if setting == "N" else "Fixed-event support and matched references")
        expected.extend(block(query, panel=panel, method=m, setting=setting, initialization=init) for m in methods)
    for m in methods:
        cells = []
        for setting in ("Z", "S", "U"):
            def reference(d, panel):
                return four(one(query, domain=d, method=m, setting=setting, panel=panel))
            for d in ("PSM", "SWaT"):
                require(all(abs(float(x) - float(y)) <= 1e-14 for x, y in zip(
                    reference(d, "Mixed target learning"),
                    reference(d, "Fixed-event support and matched references"))), (m, d, setting))
            cells.extend(reference("SMD", "Fixed-event support and matched references"))
        expected.append(cells)
    verify(2, expected)

    expected = [block(records("Table3"), setting=setting) for setting in
                ("Backbone", "Additive read", "Fourier", "Self only", "Group mean",
                 "L2 norm", "LayerNorm", "Sync. time", "Time", "Zero lag", "Full read")]
    models = ("MMA", "Group mean", "Proposed")
    for scenario, contrast in (("platform", "propagated-clean"), ("platform", "violation-propagated"),
                               ("short_response", "propagated-clean"), ("short_response", "delay-propagated"),
                               ("short_response", "weak-clean")):
        expected.append([one(records("Mechanisms"), arm=m, unit="system", scenario=scenario,
                             comparison=contrast)[k] for m in models for k in ("AUC", "AUC_sd")])
    for bank in ("sealed_warmup_discarded", "same_process_repeat"):
        expected.append([mean(float(r["system_balanced"]) for r in records("BalancedTiming")
                              if r["arm"] == m and r["bank"] == bank) for m in models])
    verify(3, expected)


def build(out):
    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        proj, sup = Path(tmp) / "Source", Path(tmp) / "Evidence"
        sup.mkdir()
        for name in ("main.tex", "references.bib", "Abstract-and-contributions.tex",
                     "figures/case_SWAT_failure.png", "figures/case_SWAT_success.png",
                     *(f"figures/range_c_{x}.pdf" for x in
                       ("architecture", "motivation", "adaptation", "factorial")),
                     *(f"tables/{x}.tex" for x in ("format", "main_tables", "table1", "table2", "table3"))):
            p = proj / name
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(SOURCE / name, p)
            if name in {"main.tex", "references.bib"}:
                text = p.read_text(encoding="utf8")
                before = "iTrust, Singapore University of Technology and Design"
                if name == "main.tex":
                    before += "}. n.d."
                require(text.count(before) == 1, name)
                p.write_text(text.replace(before, CREDIT + ("}. n.d." if name == "main.tex" else "")),
                             encoding="utf8")
        (proj / "README.md").write_text(
            "# Building the paper\n\nUse Tectonic with its standard bundle. Run `tectonic main.tex` "
            "at the root and `tectonic main_tables.tex` inside `tables/` for a separate table proof. "
            "Use UTF-8. The bibliography is embedded in main.tex. The BibTeX file is editable reference material. "
            "No data, network paths to experiments or trained models are needed.\n", encoding="utf8")
        compile_tex(proj, "main", out / "Manuscript.pdf", 20)
        compile_tex(proj / "tables", "main_tables", out / "Tables.pdf", 3)
        zip_tree(proj, out / "LaTeX.zip")
        supplements(sup, out / "Manuscript.pdf")
        check_printed(sup, proj)
        zip_tree(sup, out / "Supplement.zip")
    items = sorted(out.iterdir())
    (out / "SHA256SUMS.txt").write_text("".join(
        hashlib.sha256(f.read_bytes()).hexdigest() + "  " + f.name + "\n" for f in items),
        encoding="ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path, help="Fresh private proof directory")
    build(parser.parse_args().destination.resolve())
