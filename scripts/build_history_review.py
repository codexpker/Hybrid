"""Rebuild review tables, figures and the optional PDF from repository evidence."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess

import pandas as pd

from build_history_formal_tables import build, label
from history_review_figures import architecture, results


ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT / "docs/experiments/timeradar_history_formal"
DRAFT = ROOT / "manuscript/next_generation_20261115/draft_geometry_frozen.md"
TABLES = {
    "public": ("1. Public detection", "2a. Frozen and mixed target use", [
        "Table 2. Absolute AP and ROC-AUC on public common grids. SMD averages all 28 machines.",
        "Table 3. Absolute VUS scores on the same public common grids. NA denotes missing compatible evidence."
    ]),
    "unlabeled": ("2a. Frozen and mixed target use", "2b. Qualified few-shot comparison", [
        "Table 4. Z and U on isolated QUERY, with all 28 SMD machines.",
        "Table 5. Z and U VUS on the same isolated QUERY."
    ]),
    "fewshot": ("2b. Qualified few-shot comparison", "3a. Structure and source objective", [
        "Table 6. Few-shot comparison on shared QUERY. All SMD rows use the same ten eligible machines.",
        "Table 7. VUS on the same few-shot populations and QUERY."
    ]),
    "ablation": ("3a. Structure and source objective", "3b. Same-weight score components, public", [
        "Table 8. Public structure and learning-objective controls. NA marks controls outside the fixed matrix.",
        "Table 9. VUS for the same public ablations."
    ]),
}


def get_panel(tables, name):
    start, stop, captions = TABLES[name]
    panel = tables.split(f"## {start}\n", 1)[1].split(f"## {stop}\n",1)[0].strip()
    blocks = panel.split("\n\n")
    assert len(blocks) == len(captions) and all(b.startswith("| Method") for b in blocks)
    return "\n\n".join(f"{block}\n\n: {caption}" for block, caption in zip(blocks, captions))


def get_pairs(out):
    data = pd.read_csv(out/"paired_entity.csv", keep_default_na=False)
    cols = ["panel","population","comparison","domain"]
    groups = {key: pd.to_numeric(df.AP).tolist() for key, df in data.groupby(cols)}
    by_method = {}
    for panel,pop,arm,stage,other,other_stage in [
        ("public","all","full","Z",a,s) for a,s in
        [("official","archive"),("LEFT","archive"),("null","Z"),("copy","Z"),
         ("self_history","Z"),("fine_history","Z"),("full","V_only")]
    ] + [
        ("query","all","full","U","full","Z"),
        *(("query","qualified","full","F",a,s) for a,s in
          (("full","Z"),("full","normal"),("initial","F")))
    ]:
        name=f"{label(arm,stage)} minus {label(other,other_stage)}"
        for domain,n in [("PSM",1),("SWaT",1),("SMD",10 if pop=="qualified" else 28)]:
            vals=groups.get((panel,pop,name,domain),[])
            expected=0 if domain=="SMD" and other in ("self_history","fine_history") else n
            if len(vals)!=expected:
                raise ValueError(f"{(name,domain)} has {len(vals)} rows, expected {expected}")
            if vals:
                by_method[panel,pop,arm,stage,other,other_stage,domain]=vals
    return by_method


def pdf(markdown, output, source):
    """Resolve evidence hyperlinks for a PDF that is portable outside the checkout."""
    repo_url="https://github.com/codexpker/Hybrid/blob/"
    evidence="151850c9e463ca5a5c79e4e0c57f5b17c8b6a0fc"
    def link(match):
        href=match[3]
        path,sep,fragment=href.partition("#")
        if not path or re.match(r"https?://",path):
            return match[0]
        if match[1]=="!":
            return match[0].replace(".png)",".pdf){width=100%}")
        target=(source.parent/path).resolve().relative_to(ROOT).as_posix()
        if not (ROOT/target).is_file():
            raise FileNotFoundError(target)
        ref=evidence if target.startswith("docs/experiments/") and Path(target).suffix==".csv" else "codex/latest"
        return f"[{match[2]}]({repo_url}{ref}/{target}{sep}{fragment})"
    body=re.sub(r"(!?)\[([^\]\n]+)\]\(([^)\n]+)\)",link,markdown)
    body=re.sub(r"(?m)^: Table \d+\. ",": ",body)
    tex_source=output.with_suffix(".print.md")
    tex_source.write_text(body, encoding="utf-8")
    env=os.environ.copy()
    env["SOURCE_DATE_EPOCH"]="1796083200"
    with_header=source==DRAFT
    args=["pandoc",tex_source.name,"-f","markdown+tex_math_single_backslash+link_attributes",
          "--pdf-engine=tectonic","-V","geometry:margin=0.78in","-V","fontsize=11pt",
          "-o",output.name]
    if with_header:
        args.extend(["--include-in-header",str(source.parent/"review_header.tex"),
                     "--lua-filter",str(source.parent/"review_layout.lua")])
    try:
        subprocess.run(args,cwd=output.parent,env=env,check=True)
    finally:
        tex_source.unlink()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--pdf",action="store_true")
    args=parser.parse_args()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    fig=out/"figures"
    fig.mkdir(exist_ok=True)
    build(FORMAL,out)
    architecture(fig)
    results(fig,get_pairs(out))
    text=DRAFT.read_text(encoding="utf-8")
    tables=(out/"TABLES.md").read_text(encoding="utf-8")
    for name in TABLES:
        pattern=rf"(<!-- BEGIN GENERATED {name} -->\n).*?(\n<!-- END GENERATED {name} -->)"
        text,count=re.subn(pattern,lambda m:m[1]+get_panel(tables,name)+m[2],text,flags=re.DOTALL)
        if count!=1:
            raise ValueError(f"Expected one generated region for {name}")
    (out/"draft.md").write_bytes(text.encode("utf-8"))
    memo=DRAFT.with_name("ADVISOR_NOTE.md")
    shutil.copyfile(memo,out/memo.name)
    if args.pdf:
        pdf(text,out/"history_context_review.pdf",DRAFT)
        pdf(memo.read_text(encoding="utf-8"),out/"advisor_note.pdf",memo)


if __name__=="__main__":
    main()
