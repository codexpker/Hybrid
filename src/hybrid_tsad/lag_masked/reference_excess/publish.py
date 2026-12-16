"""Build a self-contained report with local data and links to each released CSV."""

import hashlib
import json
from pathlib import Path
from html import escape

import mistune
from bs4 import BeautifulSoup, Comment
import pandas as pd

PARENT = "ead39f0f419e2466fbcd9a3d45e3f4c992fe4d9b"
CURRENT = "codex/latest"
MODULE = Path(__file__).parent
BASE = "https://github.com/codexpker/Hybrid"
DOC = "docs/experiments/lag_masked/range_restoration/innovation_read/relation_evidence/reference_excess"
VISUALS = {
    "overview": "候选在哪项任务上获得了增量？",
    "mechanism": "错位与弱变化的区分发生在哪一层？",
    "real": "各域七项指标及训练重复",
    "devices": "SMD 逐设备的完整 AP 差",
    "signs": "正部留下多少局部观测？",
}
SHORT = [
    "同边参考",
    "受控错位与弱变化",
    "真实完整评价",
    "负值与零值来源",
    "匹配与逐事件损益",
    "定标与正常尾部",
    "方法决定",
]
TABLES = [
    "受控背景上的系统 AUC 与配对差",
    "确认四格中已知接收端的末点统计",
    "真实完整轴上的绝对成绩与工作点",
    "相同轴上的 AP 配对差与训练范围",
    "原末点分差的同系数分解及新量",
    "被舍去负值的三种来源",
    "两种固定宽度的事件等权胜率",
    "完整 AP 损失在匹配范围内外的分配",
    "PSM QUERY 预定的三个事件",
    "相同正常源曝光的独立定标",
    "附加分变化的对称分解",
    "正常尾部及大变幅正常窗",
    "从已有文献到本次解释",
]


def payload(root):
    def t(name):
        return pd.read_csv(
            root / "tables" / (name + ".csv"), float_precision="round_trip"
        )

    def pack(x):
        return json.loads(
            x.to_json(orient="records", double_precision=10, force_ascii=False)
        )

    def nested(x, keys, cols):
        out = {}
        for k, row in x.set_index(keys)[cols].iterrows():
            key = "|".join(map(str, k))
            assert key not in out
            out[key] = [None if pd.isna(v) else round(float(v), 9) for v in row]
        return out

    real = t("full_seed")
    files = t("file_pairs").query("domain=='SMD'")
    fields = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC", "tpr5", "fpr", "tpr"]
    primary = ["Time", "Uniform", "Excess"]
    controls = {}
    for name, axis in [
        ("summary", None),
        ("lag", "lag"),
        ("noise", "noise"),
        ("visibility", "visibility"),
    ]:
        a = t("controlled_" + name)
        a = a[a.method.isin(primary)]
        if axis == "visibility":
            a = a[a.visibility != "all"]
        a = a.copy()
        a["scope"] = "all" if axis is None else axis + "-" + a[axis].astype(str)
        controls.update(
            nested(
                a,
                ["cohort", "task", "direction", "level", "scope", "method"],
                ["auc", "ap", "fpr", "tpr", "tpr5"],
            )
        )
    signs = {}
    levels = ["end", "abs", "sum", "diff"]
    for table, is_synthetic in [("sign_summary", True), ("distribution", False)]:
        a = t(table).query("field=='delta' and stage=='view'").copy()
        if is_synthetic:
            a["scope"] = a.cohort + "|" + a.task
            a["kind"] = a.cell
        else:
            a["scope"] = a.domain + "|" + a.panel
            a["kind"] = a.group
        signs.update(
            nested(
                a,
                ["scope", "kind", "component"],
                ["neg", "zero", "pos", "negative", "positive"],
            )
        )
    return dict(
        real=pack(real[["domain", "panel", "method", "seed"] + fields]),
        metrics=fields,
        methods=primary,
        devices=pack(files[["file", "panel", "comparison", "AP", "seed"]]),
        controls=controls,
        signs=signs,
        components=levels,
        overview=pack(t("ap_intervals").query("method=='Excess-Time'")),
        control_ci=pack(
            t("controlled_intervals").query(
                "method=='Excess-Time' and cohort=='confirm' and direction=='paired'"
            )
        ),
    )


def document(path, sid):
    parser = mistune.create_markdown(escape=False, plugins=["table"])
    soup = BeautifulSoup(parser(path.read_text("utf8")), "html.parser")
    title = soup.h1.get_text()
    soup.h1.decompose()
    if sid == "s":
        soup.p.decompose()
        assert len(soup.find_all("table")) == len(TABLES)
        for i, t in enumerate(soup.find_all("table")):
            wrapper = soup.new_tag(
                "div",
                attrs={
                    "class": "table-frame",
                    "role": "region",
                    "aria-label": TABLES[i],
                    "tabindex": "0",
                },
            )
            t.wrap(wrapper)
            caption = soup.new_tag("caption")
            caption.string = "表 " + str(i + 1) + "　" + TABLES[i]
            t.insert(0, caption)
            for cell in t.select("th"):
                cell["scope"] = "col"
            for row in t.select("tbody tr"):
                cols = row.find_all("td")
                if len(cols) > 1 and cols[1].get_text() == "Excess":
                    row["class"] = "focus"
                if i == 2 and cols[0].get_text() == "↳":
                    cols[0].string = ""
        figlist = soup.find_all(string=lambda x: isinstance(x, Comment))
        assert len(figlist) == len(VISUALS)
        for i, mark in enumerate(figlist):
            key = mark.strip().split(":")[1]
            chart = soup.new_tag("figure", attrs={"id": key})
            caption = soup.new_tag("figcaption")
            caption.string = f"图 {i + 1}　{VISUALS[key]}"
            chart.append(caption)
            chart.append(soup.new_tag("div", attrs={"class": "controls"}))
            chart.append(
                soup.new_tag("div", attrs={"class": "plot", "aria-live": "polite"})
            )
            mark.replace_with(chart)
    for i, h in enumerate(soup.select("h2")):
        h["id"] = sid + str(i + 1)
    for link in soup.find_all("a", href=True):
        q = link["href"]
        if q in {"README.md", "report.html", "REPRODUCTION.md", "PROTOCOL.md"}:
            link["href"] = {
                "README.md": "#top",
                "report.html": "#top",
                "REPRODUCTION.md": "#reproduction",
                "PROTOCOL.md": "#protocol",
            }[q]
        elif q.startswith("../"):
            import posixpath

            dest = posixpath.normpath(posixpath.join(DOC, q))
            assert not dest.startswith("../")
            ref = (
                CURRENT
                if dest.startswith(("tests/", "src/"))
                or dest == "docs/research_scope.md"
                else PARENT
            )
            kind = "tree" if q.endswith("/") else "blob"
            link["href"] = f"{BASE}/{kind}/{ref}/{dest}"
    return title, str(soup)


def build(root):
    root = Path(root)
    title, content = document(root / "README.md", "s")
    sections = []
    for name, tag in [("PROTOCOL", "protocol"), ("REPRODUCTION", "reproduction")]:
        heading, body = document(root / (name + ".md"), tag)
        sections.append(
            f'<details id="{tag}"><summary>{escape(heading)}</summary>{body}</details>'
        )
    index = []
    for csv in sorted((root / "tables").glob("*.csv")):
        b = csv.read_bytes().replace(b"\r\n", b"\n")
        n = len(b.splitlines()) - 1
        digest = hashlib.sha256(b).hexdigest()
        index.append(
            f'<a href="tables/{csv.name}" title="SHA-256 · {digest}">{csv.stem}<small>{n:,} 行</small></a>'
        )
    assert len(index) == 60
    data = json.dumps(
        payload(root), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("</", "<\\/")
    style = (MODULE / "reader.css").read_text("utf8")
    script = (MODULE / "reader.js").read_text("utf8")
    links = "".join(
        f'<a href="#s{i}"><span>0{i}</span>{s}</a>' for i, s in enumerate(SHORT, 1)
    )
    page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)} · Hybrid</title>
<style>{style}</style></head>
<body id="top">
<a class="skip" href="#report">跳至报告</a>
<header><div><a href="#top"><b>Hybrid</b>　<span>多变量异常检测研究</span></a>
<a href="#protocol">事前协议</a><a href="#reproduction">复现</a><a href="#files">数据表</a>
<button id="print" type="button">打印</button></div></header>
<div class="layout"><aside><nav aria-label="报告目录">
<a href="#top" class="home">主要发现</a>{links}
<hr><a href="#protocol">固定协议</a><a href="#reproduction">复现说明</a><a href="#files">CSV 索引 ↘</a>
</nav></aside><main id="report">
<div class="overline">2026.12.16　 /　冻结模型实验　 /　Time-G + Generic-S</div>
<h1>{escape(title)}</h1>
<article>{content}</article>
<section class="supp"><div class="overline">附录　 /　协议、复现和数据</div>
{"".join(sections)}
<details id="files"><summary>60 张全精度表与结果索引</summary>
<p>解压审阅包后，表格链接打开同目录下的 CSV。停留在文件名上可查看 SHA-256。核心图表使用页面内数据，离线可切换。</p>
<div class="files">{"".join(index)}</div></details></section>
<footer>Hybrid　·　单一冻结读出　/　<small>原始观测和权重按原权限保存</small></footer>
</main></div>
<script id="dataset" type="application/json">{data}</script>
<script>{script}</script>
</body></html>
"""
    (root / "report.html").write_text(page, encoding="utf8", newline="\n")
    print(
        "Standalone report with 5 interactive figures, 13 tables and 60 linked data tables."
    )
