"""Render a self-contained HTML report from offline paired tables and the interpretation."""

import sys
from pathlib import Path
import pandas as pd
import mistune

CSS = """
:root{color-scheme:light;--ink:#152e3d;--sea:#056859;--line:#d4e1df}
body{margin:0;color:var(--ink);background:#f5f7f6;font:16px/1.82 'Segoe UI','Microsoft YaHei',sans-serif}
header{background:#132f40;color:white;padding:44px max(5%,(100% - 1010px)/2)}
header small{color:#82dac8;letter-spacing:.15em}
h1{font-size:clamp(26px,4vw,40px);line-height:1.3}header p{color:#d7e7ee}
main{max-width:1010px;margin:auto;padding:24px 4% 60px}
h2{margin:44px 0 15px;line-height:1.4;color:#164c61}
h3{font-size:18px;color:var(--sea);margin:30px 0 8px}
p,li{max-width:88ch}
strong{color:var(--sea)}
a{color:var(--sea);text-underline-offset:4px}
section{background:white;padding:8px 24px 20px;border-radius:10px;margin:24px 0}
nav{display:flex;flex-wrap:wrap;gap:18px;font-weight:600}
.scroll{overflow:auto} table{width:100%;border-collapse:collapse;font:14px/1.5 'Segoe UI','Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}
th,td{padding:7px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap}
th{border-top:2px solid #204357;background:#eaf1f0}
th:first-child,td:first-child{text-align:left}
tr:last-child td{border-bottom:2px solid #204357} tr:hover{background:#edf6f3}
svg{display:block;width:100%;max-width:900px}
details{margin-top:15px}summary{cursor:pointer;color:var(--sea)}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:14px;background:#eff4f4;padding:15px}
@media print{body{font-size:11pt;background:white}header{background:none;color:#111}header p,header small{color:#111}tr,svg{break-inside:avoid}table{font-size:8pt}th,td{padding:3px}section{padding:0}nav{display:none}}
"""


def draw(frame):
    a = frame.query("arm=='D' and level=='system' and read=='A2'").pivot(
        index="mult", columns="length", values="auc"
    )
    s = [
        '<svg viewBox="0 0 730 318" aria-label="D A2 敏感性" font-family="Segoe UI,Microsoft YaHei" text-anchor="middle">'
    ]
    for j, col in enumerate(a.columns):
        s.append(f'<text x="{144 + 95 * j}" y="26">{col} 点</text>')
    for i, (mult, values) in enumerate(a.iterrows()):
        y = 38 + 45 * i
        s.append(f'<text x="50" y="{y + 25}">{mult:g}σ</text>')
        for j, v in enumerate(values):
            x = 100 + j * 95
            stroke = "#a84418" if j == 3 and i == 2 else "none"
            alpha = min(1, max(0.06, (v - 0.5) * 4))
            ink = "white" if alpha > 0.60 else "#112d40"
            s.append(
                f'<rect x="{x}" y="{y}" width="89" height="40" rx="3" fill="#006c60" fill-opacity="{alpha:.3f}" stroke="{stroke}" stroke-width="2"/><text x="{x + 44}" y="{y + 26}" fill="{ink}">{v:.3f}</text>'
            )
    return "".join(s) + "</svg>"


def render(root):
    def f(name):
        return pd.read_csv(root / (name + ".csv"))

    md = mistune.create_markdown(plugins=["table"])

    def table(name, df, columns=None):
        if columns:
            df = df[columns.split()]
        df = df.rename(
            columns={
                "read": "评分",
                "level": "层级",
                "arm": "模型",
                "method": "模型",
                "stage": "状态",
                "domain": "数据",
                "noise": "噪声",
                "cell": "格",
                "task": "数据",
                "prediction": "联合",
                "prior": "严格过去",
                "own": "自身",
                "joint": "联合",
                "visible_rmse": "可见 RMSE",
                "missing_rmse": "不可见 RMSE",
                "slope": "斜率",
                "contrast": "比较",
                "pair": "正确候选",
                "pass_exceed": "合法超阈",
                "break_exceed": "违规超阈",
                "net": "TPR−FPR",
                "gain": "响应斜率",
                "mult": "幅度",
            }
        )
        html = df.to_html(
            index=False, border=0, float_format=lambda x: f"{x:.5f}", na_rep="—"
        )
        return f'<h3>{name}</h3><div class="scroll">{html}</div>'

    parts = [
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>自身历史之外的关系信息</title><style>"""
        + CSS
        + """</style>
<header><small>HYBRID · MULTIVARIATE DETECTION</small><h1>先预测自身，再读取其他变量</h1>
<p>关系条件化与分数阶坐标的配对比较 · 单训练种子 · 窗末检测</p></header>
<main><nav><a href="#normal">正常预测</a><a href="#mechanism">受控变化</a><a href="#public">公开检测</a><a href="#transfer">混合学习</a><a href="#method">方法与复现</a></nav>"""
    ]
    parts.append(md((root / "FINDINGS.md").read_text(encoding="utf-8")))
    parts.append(
        '<section id="normal"><h2>自身历史之外的增量</h2><p>A / B 使用原始关系，C / D 使用自身残差。A / C 是纯时域，B / D 是共享分数阶。表中 original 和 frozen 均指原论文模型，后者用于合成参照。B1 是第四轮关系引导。</p>'
    )
    z = f("normal_macro").query("mode=='Z'")
    parts.append(
        table(
            "正常留出 · 全位置 RMSE 与末点 RMSE",
            z,
            "task cell zero past own joint own_last joint_last",
        )
    )
    parts.append(
        table(
            "合成跟随变量 · 六个条件等权",
            f("prediction_macro"),
            "arm visible_rmse missing_rmse gain visible pair",
        )
    )
    parts.append(
        '</section><section id="mechanism"><h2>弱变化与配平传播</h2><p>official 是原正式评分，abs 仅保留绝对误差，A2 使用已有六长度区间统计。已知接收通道仅用于局部诊断。单独使用回归或 Oracle 时没有神经嵌入项。</p>'
    )
    weak = f("weak_macro").query("bank=='confirm' and sign=='both' and read!='abs'")
    parts.append(
        table(
            "原八点双向偏移 · 未知位置",
            weak.query("level=='system'"),
            "arm read auc ap fpr tpr net tpr5",
        )
    )
    parts.append(
        table(
            "原八点双向偏移 · 接收通道",
            weak.query("level=='local'"),
            "arm read auc ap fpr tpr net",
        )
    )
    parts.append(
        "<h3>强度与持续时间 · 完整候选 A2 系统 AUC</h3>"
        + draw(f("grid_macro"))
        + "<p>橙框是网格中的原强度。每层前 96 个背景用于敏感性曲线，上表使用每层全部 1,024 个背景。</p>"
    )
    parts.append(
        table(
            "配平时滞 · 未知位置",
            f("timing_macro").query("read!='abs' and level=='system'"),
            "arm read auc ap early late pass_exceed break_exceed",
        )
    )
    parts.append(
        table(
            "配对系统 AUC 差 · 背景重采样 95% 区间",
            f("paired_auc").query("read=='A2'"),
            "task reference delta low high",
        )
    )
    parts.append(
        "<p>差为 D+A2 减对应参照，interaction 为 D−B−C+A。重采样 500 次，时滞同批跨层共用背景索引。区间不包括训练间波动。</p></section>"
    )
    met = "AP ROC_AUC VUS_PR VUS_ROC fpr tpr"
    a = f("absolute")
    parts.append(
        '<section id="public"><h2>冻结公共检测</h2><p>同轴绝对值，SMD 先逐机再等权，SKAB 先段后文件。A2 仅作诊断。全部域都已经开发暴露。</p>'
    )
    pub = a.query("panel=='public' and stage=='Z'")
    for domain in ["PSM", "SWAT", "SMD", "SKAB"]:
        rows = pub[pub.domain == domain]
        parts.append(
            table(
                domain.replace("SWAT", "SWaT"),
                rows.query("read=='official' or (read=='abs' and method=='OLS')"),
                "method read n " + met,
            )
        )
        parts.append(
            "<details><summary>相同区间读出</summary>"
            + table("A2", rows.query("read=='A2'"), "method n " + met)
            + "</details>"
        )
    parts.append(
        table(
            "SMD 逐机差 · 三台最大正增量占比",
            f("dispersion").query(
                "domain=='SMD' and panel=='public' and read=='official'"
            ),
            "contrast mean median wins ties losses top3",
        )
    )
    parts.append('</section><section id="transfer"><h2>混合学习 · PSM 隔离 QUERY</h2>')
    parts.append(
        table(
            "全程使用源正常标尺",
            a.query(
                "panel=='query' and domain=='PSM' and method in ['D','original'] and read=='official'"
            ),
            "method stage " + met,
        )
    )
    parts.append(
        table("同轴配对", f("transfer").query("read=='official'"), "contrast " + met)
    )
    parts.append('</section><section id="method"><h2>训练与计算</h2>')
    parts.append(
        table("训练进程计时 · 秒", f("training"), "cell stage step seconds parameters")
    )
    parts.append(
        table(
            "评分 · 共享 A40，含诊断与抽查",
            f("cost"),
            "cell stage domain n seconds rate",
        )
    )
    parts.append(
        "<h2>数学定义与复现</h2>"
        + md((root / "README.md").read_text(encoding="utf-8").split("## 机制")[1])
    )
    parts.append("</section></main></html>")
    (root / "report.html").write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    render(Path(sys.argv[1]))
