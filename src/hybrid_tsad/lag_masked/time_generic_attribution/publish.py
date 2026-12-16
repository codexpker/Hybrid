"""Publish a self-contained research reader and refresh tagged paper tables directly from the paired CSVs."""

import argparse
import html
import json
from pathlib import Path
import re

from .design import DOC, SEEDS, records, read
from .contrasts import ORDER
from .tables import M

HERE = Path(__file__).parent
DOMAINS = [
    ("PSM", "public"),
    ("SWAT", "public"),
    ("SMD", "public"),
    ("SKAB", "public"),
    ("PSM", "query"),
    ("SMD", "query"),
]
LABELS = {"timing": "配平时滞", "weak": "±0.35σ × 8", "strong": "±1.0σ × 32"}
BLOCKS = ["主模型收益", "训练目标取舍", "表示交互"]
CUTS = ["AP", "ROC-AUC", "VUS-PR", "VUS-ROC", "TPR@5%", "源阈值 FPR", "源阈值 TPR"]
COMPARE = ["Generic-Time", "Generic-FrFT", "FrFT-Base", "FrFT-Generic", "interaction"]
MATRIX = [
    "Time 内 G−B",
    "FrFT 内 G−B",
    "Base 下 FrFT−Time",
    "Generic 下 FrFT−Time",
    "交互 I",
]


def axis(d, p):
    return ("SWaT" if d == "SWAT" else d) + (" · QUERY" if p == "query" else " · 公共")


def number(x, diff=False, n=5):
    return format(float(x), ("+" if diff else "") + f".{n}f").replace("-", "−")


def table(head, rows):
    def line(v):
        assert len(v) == len(head)
        return "| " + " | ".join(map(str, v)) + " |"

    return "\n".join(
        [
            line(head),
            line(["---", *(["---:"] * (len(head) - 1))]),
            *[line(v) for v in rows],
        ]
    )


def paired_tables(root):
    def idx(f, *fields):
        rows = records(root / (f + ".csv"))
        result = {tuple(z[h] for h in fields): z for z in rows}
        assert len(rows) == len(result)
        return result

    head = ("domain", "panel")
    pair = idx("paired", *head, "comparison")
    ab = idx("main", *head, "representation", "objective")
    syn = idx(
        "mechanisms",
        "representation",
        "objective",
        "task",
        "direction",
        "read",
        "level",
    )
    syneff = idx(
        "mechanism_effects", "comparison", "task", "direction", "read", "level"
    )
    bounds = idx("ap_intervals", *head, "statistic", "seed")
    rows = []
    joint = []
    all_rows = []
    diag = []
    decomp = idx("diagnostics", *head, "representation", "objective")
    for d, p in DOMAINS:
        a = axis(d, p)
        v = pair[d, p, "Generic-Time"]
        b = ab[d, p, "Time", "Base"]
        g = ab[d, p, "Time", "Generic"]
        h = bounds[d, p, "Generic-Time", "mean"]
        ci = (
            "固定片段"
            if h["lo"].lower() in ("", "nan")
            else f"[{number(h['lo'], True)}, {number(h['hi'], True)}]"
        )
        rows.append(
            [
                a,
                number(b["AP"]),
                number(g["AP"]),
                number(v["AP"], True),
                number(v["AP_std"]),
                v["AP_wins"] + "/3",
                ci,
            ]
        )
        joint.append([a, *[number(pair[d, p, key]["AP"], True) for key in COMPARE]])
        for r, o in ORDER:
            x = ab[d, p, r, o]
            all_rows.append([a, r, o, *[number(x[k]) for k in M]])
        if p == "query":
            for o in ("Base", "Generic"):
                q = decomp[d, p, "Time", o]
                diag.append(
                    [
                        d + " · " + o,
                        *[
                            number(q[k], k in ("read_AP", "cosine_gap"))
                            for k in (
                                "own_AP",
                                "joint_AP",
                                "read_AP",
                                "direct_AP",
                                "AP",
                                "cosine_gap",
                            )
                        ],
                    ]
                )
    mech = []
    for task in ["weak", "timing", "strong"]:
        for level in ("local", "system"):
            base = (task, "both", "official", level)
            y = syneff["Generic-Time", *base]
            z = syneff["Generic-FrFT", *base]
            mech.append(
                [
                    LABELS[task],
                    "局部" if level == "local" else "系统",
                    *[number(syn[r, o, *base]["auc"]) for r, o in ORDER[:2]],
                    number(y["auc"], True, 6),
                    "["
                    + number(y["auc_lo"], True, 6)
                    + ", "
                    + number(y["auc_hi"], True, 6)
                    + "]",
                    number(z["auc"], True, 6),
                ]
            )
    labels = {
        "longest": "最长",
        "largest AP increase": "正贡献最大",
        "largest AP decrease": "负贡献最大",
    }
    focus = []
    for e in records(root / "cases.csv"):
        focus.append(
            [
                e["task"],
                labels[e["case"]],
                f"[{e['start']}, {e['stop']})",
                *[
                    number(e[k], True, 6)
                    for k in (
                        "macro_AP_change",
                        "delta_rank",
                        "event_side",
                        "normal_side",
                    )
                ],
            ]
        )
    return {
        "primary": table(
            ["范围", "Base", "Generic", "ΔAP", "配对 SD", "正向", "块重加权 95% 区间"],
            rows,
        ),
        "four": table(["范围", "表示", "目标", *CUTS], all_rows),
        "events": table(
            [
                "记录",
                "选择规则",
                "起止",
                "对 ΔAP 的贡献",
                "百分秩差",
                "事件侧",
                "正常侧",
            ],
            focus,
        ),
        "diag": table(
            [
                "QUERY",
                "own",
                "joint",
                "读取增量",
                "逐视图绝对项",
                "正式 AP",
                "再加余弦的差",
            ],
            diag,
        ),
        "mechanism": table(
            [
                "任务",
                "位置",
                "Time Base",
                "Time Generic",
                "Time 差",
                "背景配对 95% 区间",
                "FrFT 差",
            ],
            mech,
        ),
        "interaction": table(["范围", *MATRIX], joint),
    }


def update(root):
    f = root / "README.md"
    original = read(f)
    body = original
    for k, t in paired_tables(root).items():
        a, b = f"<!-- table:{k} -->", "<!-- /table -->"
        body, n = re.subn(
            re.escape(a) + ".*?" + re.escape(b),
            lambda _: a + "\n\n" + t + "\n\n" + b,
            body,
            flags=re.S,
        )
        assert n == 1, k
    if body != original:
        f.write_text(body, encoding="utf8", newline="\n")
    return body


def payload(root):
    def pick(f, fields):
        return [
            {
                k: float(v)
                if k in M or k.startswith("AP_") or k in ["auc", "auc_lo", "auc_hi"]
                else v
                for k, v in row.items()
                if k in fields
            }
            for row in records(root / (f + ".csv"))
        ]

    return json.dumps(
        dict(
            panels=[axis(*a) for a in DOMAINS],
            keys=DOMAINS,
            metrics=M,
            labels=CUTS,
            contrasts=COMPARE,
            comparisons=MATRIX,
            seeds=SEEDS,
            deltas=pick("effects", ["domain", "panel", "comparison", "seed", *M]),
            devices=pick(
                "devices",
                ["file", "panel", "comparison", "AP", *[f"AP_{s}" for s in SEEDS]],
            ),
            timing=[
                p
                for p in pick(
                    "mechanism_effects",
                    [
                        "task",
                        "level",
                        "direction",
                        "read",
                        "comparison",
                        "auc",
                        "auc_lo",
                        "auc_hi",
                    ],
                )
                if p["task"] == "timing" and p["comparison"] in COMPARE[:2]
            ],
        ),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("</", "<\\/")


def render(root):
    from bs4 import BeautifulSoup
    import mistune

    md = mistune.create_markdown(escape=False, plugins=["table"])
    body = update(root)
    body = re.sub(r"<!-- (?:table:\w+|/table) -->", "", body)
    body = re.sub(
        r"<!-- figure:(\w+) -->", r'<figure class="figure" id="plot-\1"></figure>', body
    )
    soup = BeautifulSoup(md(body), "html.parser")
    title = soup.h1.get_text()
    soup.h1.decompose()
    names = [
        "公共排名和冻结 QUERY",
        "事件配对",
        "读出分解",
        "受控任务",
        "表示交互",
        "四格全表",
    ]
    assert len(soup.find_all("table")) == len(names)
    for k, (t, name) in enumerate(zip(soup.find_all("table"), names, strict=True)):
        t["aria-label"] = name
        t.wrap(
            soup.new_tag(
                "div",
                attrs={
                    "class": "tablewrap",
                    "tabindex": "0",
                    "role": "region",
                    "aria-label": name,
                },
            )
        )
        for row in t.tbody.find_all("tr"):
            for j, td in enumerate(row.find_all("td")):
                s = td.get_text()
                if j > 0 and s.startswith(("+", "−")):
                    td["class"] = "inc" if s.startswith("+") else "dec"
    for a in soup.find_all("a"):
        href = a["href"]
        if href.startswith("../"):
            a["href"] = (
                "https://github.com/codexpker/Hybrid/blob/99b884a1e331fce3d3748590fad46d5e03fe9531/"
                + (DOC.parent / href[3:]).as_posix()
            )
    num = len(soup.find_all("h2"))
    assert num == 3
    for j, h in enumerate(soup.find_all("h2")):
        h["id"] = f"part{j + 1}"
        h["dataNo"] = f"0{j + 1}"
    links = "".join(
        f'<a href="#part{i + 1}"><b>0{i + 1}</b> {t}</a>' for i, t in enumerate(BLOCKS)
    )
    # Keep the 24-row table available without loading a third-party chart package.
    primary = soup.find("blockquote")
    callout = str(primary.extract())
    final = soup.find_all("table")[-1].parent
    fold = soup.new_tag("details")
    final.wrap(fold)
    label = soup.new_tag("summary")
    label.string = "展开三种子均值 · 六个评价范围 × 四格 × 七项指标"
    fold.insert(0, label)
    output = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>{html.escape(title)}</title>
<style>{read(HERE / "reader.css")}</style></head><body>
<header><div class="wrap"><div class="strap"><span>HYBRID &nbsp; / &nbsp; 多变量异常检测</span><time>2026.12.16</time></div>
<h1>{html.escape(title)}</h1>{callout}</div></header>
<nav><div class="wrap">{links}<a href="REPRODUCTION.md">复现材料 ↗</a></div></nav>
<main class="wrap">{soup}</main>
<footer><div class="wrap">正常源续训 · 匹配目标比较<a href="#">返回页首 ↑</a></div></footer>
<script id="data" type="application/json">{payload(root)}</script>
<script>{read(HERE / "reader.js")}</script></body></html>\n"""
    (root / "report.html").write_text(output, encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=DOC)
    render(parser.parse_args().dir)
