"""Self-contained Chinese report. Render every number from the committed CSVs."""

import argparse
from html import escape
import math
from pathlib import Path
import re
import numpy as np
from ..time_generic_attribution.tables import load
from .design import DOC, ARMS

PARENT = ("Base", "Generic")
MARKS = ["Normal", "Pair", "Interaction"]
COHORTS = (
    ("PSM", "public"),
    ("SWAT", "public"),
    ("SMD", "public"),
    ("SKAB", "public"),
    ("PSM", "query"),
    ("SMD", "query"),
)
CONTRASTS = ("Interaction-Normal", "Interaction-Pair", "Pair-Normal")
AXES = {
    "both": "合并",
    "EL-EE": "EL 对 EE",
    "LE-LL": "LE 对 LL",
    "positive": "正向",
    "negative": "负向",
}
TASKS = {"timing": "配平时滞", "weak": "八点弱变化", "strong": "持续正控"}


def display(a):
    return {
        "SWAT": "SWaT",
        "Generic": "Time-Generic",
        "Base": "Time-Base",
        "Synthetic": "合成",
    }.get(a, a)


def safe(x):
    return escape(str(x), quote=True)


def scalar(x, n=4):
    if not np.isfinite(x):
        return "—"
    return f"{x:.{n}f}".replace("-", "−")


def signed(x, n=5):
    if not np.isfinite(x):
        return "—"
    return f"{x:+.{n}f}".replace("-", "−")


def pct(x, n=1):
    return scalar(x * 100, n) + "%"


def color(x, n=5):
    name = "pos" if x > 0 else ("neg" if x < 0 else "")
    return f'<span class="{name}">{signed(x, n)}</span>'


def sgn(a):
    return a.replace("-", " − ")


def table(headers, rows):
    head = "".join(f"<th scope='col'>{safe(x)}</th>" for x in headers)
    body = []
    for values in rows:
        assert len(values) == len(headers)
        css = "mark" if "Interaction" in values[:2] else ""
        fields = "".join(f"<td>{v}</td>" for v in values)
        body.append(f'<tr class="{css}">{fields}</tr>')
    assert body
    return f'<div class="box" tabindex="0"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def details(key, body):
    return f"<details><summary>{key}</summary>{body}</details>"


def hint(text):
    return f'<p class="hint">{text}</p>'


def sub(text):
    return f'<p class="sub">{text}</p>'


def files(*items):
    return (
        '<div class="files">'
        + "".join(f'<a href="{s}">{label}</a>' for s, label in items)
        + "</div>"
    )


def deck(name, items):
    tabs = ""
    bodies = ""
    for i, (title, body) in enumerate(items):
        ident = f"{name}{i}"
        tabs += f'<button type="button" aria-controls="{ident}" aria-pressed="{str(i == 0).lower()}">{title}</button>'
        bodies += f'<div class="sheet" id="{ident}"><div class="section-label">{title}</div>{body}</div>'
    return f'<div class="deck"><div class="tabs">{tabs}</div>{bodies}</div>'


def section(num, ref, title, body):
    return f'<section id="{ref}"><h2><span>{num:02}</span>{title}</h2>{body}</section>'


def pick(frame, **kwargs):
    sel = np.ones(len(frame), bool)
    for k, v in kwargs.items():
        sel &= frame[k].to_numpy() == v
    sub = frame.loc[sel]
    assert len(sub) == 1, (len(sub), kwargs)
    return sub.iloc[0]


def notes(root):
    md = (root / "README.md").read_text("utf-8")
    text = {}
    for name, body in re.findall(r"<!-- report:(\w+) -->\s*([^\n]+)", md):
        text[name] = re.sub(
            r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escape(body.strip())
        )
    return text


def forest(data, label):
    bounds = max(abs(x) for _, u, lo, hi in data for x in (u, lo, hi) if np.isfinite(x))
    bound = max(0.001, math.ceil(bounds * 1000) / 1000)
    rows = f'<div class="forest"><div>配对差</div><div class="axis"><span>{signed(-bound, 3)}</span><span>0</span><span>{signed(bound, 3)}</span></div><div class="r head">{label} · 95% 区间</div>'
    for name, v, lo, hi in data:
        cls = "pos" if v >= 0 else "neg"
        ci = (
            f'<i class="ci" style="left:{50 + 50 * lo / bound:.4f}%;width:{50 * (hi - lo) / bound:.4f}%"></i>'
            if np.isfinite(lo)
            else ""
        )
        desc = (
            f"<span>［{signed(lo)}, {signed(hi)}］</span>"
            if np.isfinite(lo)
            else "<span>区间未估计</span>"
        )
        rows += f'<div>{name}</div><div class="track {cls}">{ci}<i class="dot" style="left:{50 + 50 * v / bound:.4f}%"></i></div><div class="r">{color(v)} {desc}</div>'
    return rows + "</div>"


def intro(t):
    return f"""<div class="twocol"><div class="quartet" aria-label="对角为真实窗口，交叉格只替换接收端">
    <div>其他通道 ↓</div><div>接收 E</div><div>接收 L</div>
    <div>E</div><div class="diag"><b>EE</b>原窗</div><div class="off"><b>EL</b>交叉</div>
    <div>L</div><div class="off"><b>LE</b>交叉</div><div class="diag"><b>LL</b>原窗</div></div>
    <div><p>同一条正常记录上，相距 4、8 或 16 点的两个 192 点窗口组成一组。把一个接收通道的完整轨迹互换，逐通道内容严格配平。三个条件从同一种子的 Time-Base 独立续训 2,000 步。</p>
    <div class="math">D = [(s<sub>EL</sub> − s<sub>EE</sub>) + (s<sub>LE</sub> − s<sub>LL</sub>)] / 2</div></div></div>
    <p><strong>Normal</strong> 只延续正常目标。<strong>Pair</strong> 在每组的四对分差上分别求 softplus 再平均。<strong>Interaction</strong> 先得到 D，再计算 softplus(1 − D/a)。a 是对应父模型在源正常窗上的分数标准差。两臂按同样规则一次定权。训练每步轮换一组互补遮挡，部署保留五组神经分数平均。</p>
    <p>{t["design"]}</p>
    <details><summary>与完整轨迹 Relation、DOSE 和逆序读出的区别</summary>
    <p>配平完整轨迹沿用旧 Relation 的思路。旧 Relation 跨两个四格比较 16 对，本轮 Pair 在同一个近时四格内比较 4 对。DOSE 已做过正式 NLL 的全网排序，提示同背景胜率和跨背景排名可能分离。逆序四 logit 只学习冻结网络之外的统计读出。</p>
    <p>此处更改的是四格内部的计算次序。Time 的可见历史预测、多滞后读取、MMA 编码和重构头一起更新，部署仍用窗末绝对偏差与末片余弦偏离。没有额外的统计分或故障标签。四格交叉仅作对应关系代理，不能认证真实因果。</p></details>"""


def training(root):
    assets = load(root, "assets")
    effects = load(root, "updates")
    checks = load(root, "checks")
    rows = []
    for a in assets.itertuples():
        r = pick(effects, kind=a.kind, seed=a.seed, arm=a.arm)
        rows.append(
            [
                "合成" if a.kind == "syn" else "真实",
                a.seed,
                a.arm,
                scalar(a.weight, 5),
                scalar(r.preclip, 3),
                scalar(r.update_vs_normal, 5),
                scalar(r.function_mae_vs_normal, 6),
                scalar(a.seconds, 1),
                f"<code>{a.sha256[:10]}</code>",
            ]
        )
    text = hint(
        f"同权关闭读取并沿正式分数次序回传，最大 |D| 为 {checks.own_max_D.max():.2e}，梯度范数至多 {checks.own_grad_norm.max():.2e}。首步比较用相同空 AdamW，Δθ 和分数平均绝对差均相对同初态 Normal。"
    )
    return details(
        "查看 12 个训练端点与一步干预",
        text
        + table(
            [
                "训练",
                "种子",
                "条件",
                "λ",
                "裁剪前范数",
                "‖Δθ‖",
                "分数差",
                "秒",
                "摘要前缀",
            ],
            rows,
        )
        + files(
            ("assets.csv", "权重索引"),
            ("gradients.csv", "分组梯度"),
            ("updates.csv", "一步干预"),
            ("checks.csv", "加速与旁路"),
            ("training.csv", "训练曲线"),
        ),
    )


def source_table(root, t):
    src = load(root, "source_summary")
    risk = load(root, "source_risk_summary")

    def panel(role):
        rows = []
        dist = []
        variations = []
        for d in ("TEP", "HAI", "Synthetic"):
            for arm in ARMS:
                subset = dict(source=d, role=role, statistic=arm, offset=0)
                u = pick(src, **subset, direction="both")
                el, le = [pick(src, **subset, direction=k) for k in ("EL-EE", "LE-LL")]
                a = pick(risk, **subset)
                for b, name in ((u, "D"), (el, "EL−EE"), (le, "LE−LL")):
                    dist.append(
                        [
                            display(d),
                            arm,
                            name,
                            *[
                                scalar(b[k], 5)
                                for k in ("mean", "p05", "median", "p95")
                            ],
                            pct(b.win),
                            scalar(b.auc, 5),
                            scalar(b.ap, 5),
                        ]
                    )
                variations.append(
                    [
                        display(d),
                        arm,
                        scalar(a.jensen_gap, 5),
                        scalar(a.diagonal_distance, 5),
                        scalar(a.cross_distance, 5),
                        pct(u.both_win),
                        pct(u.opposed),
                        scalar(a.p99, 5),
                    ]
                )
                rows.append(
                    [
                        display(d),
                        arm,
                        scalar(u["mean"], 5),
                        scalar(u["median"], 5),
                        pct(u.win),
                        pct(el.win),
                        pct(le.win),
                        scalar(u.auc, 5),
                        scalar(u.ap, 5),
                        scalar(a.joint_mse, 4),
                        scalar(a.p95, 4),
                    ]
                )
        block = table(
            [
                "来源",
                "续训",
                "均值 D",
                "中位 D",
                "D > 0",
                "EL 胜",
                "LE 胜",
                "AUC",
                "AP",
                "正常 MSE",
                "正常 P95",
            ],
            rows,
        )
        block += details(
            "D 和两方向的配对分差分布",
            table(
                [
                    "来源",
                    "续训",
                    "方向",
                    "均值",
                    "P05",
                    "中位数",
                    "P95",
                    "正差率",
                    "AUC",
                    "AP",
                ],
                dist,
            )
            + hint(
                "D 行的 AUC 和 AP 用两方向合并后的原始系统分数。分位数和正差率才在配对分差上计算，先分种子再汇总。"
            ),
        )
        block += details(
            "两个方向是否同时正确，以及分数离散程度",
            table(
                [
                    "来源",
                    "续训",
                    "Jensen 差",
                    "原窗间距",
                    "交叉间距",
                    "双向均升",
                    "方向相反",
                    "正常 P99",
                ],
                variations,
            )
            + hint(
                "Jensen 差用同一组神经分数计算逐对损失减交互损失，再平均五组。间距为两个正常或交叉窗口的正式分数绝对差的均值。"
            ),
        )
        return block

    body = f"<p>{t['proxy']}</p>" + deck(
        "src", [("训练偏移 4/8/16", panel("seen")), ("留出偏移 6/12/24", panel("held"))]
    )
    body += hint(
        "每来源、每组偏移各 360 个独立于训练的四格，真实源为三次训练平均，合成为一次训练。胜率在同四格内计算，AUC 与 AP 汇集该来源全部背景。完整正常窗 MSE 和分数 P95 分别反映预测风险与上尾。"
    )
    body += f"<p>{t['dispersion']}</p>"
    return body + files(
        ("source.csv", "逐源与偏移"),
        ("source_scores.csv", "四格分数"),
        ("source_risk.csv", "正常风险与分散度"),
        ("exposure.csv", "构造覆盖"),
        ("proposals.csv", "通道分布"),
    )


def mechanism(root, t):
    f = load(root, "mechanism_summary")

    def view(kind, read):
        marks = (["Base", "Generic"] if kind == "syn" else []) + MARKS

        def point(a, k="timing", d="both", level="system"):
            return pick(
                f, kind=kind, read=read, level=level, task=k, statistic=a, direction=d
            )

        rows = []
        for a in marks:
            u = point(a)
            rows.append(
                [
                    display(a),
                    scalar(u.auc, 5),
                    scalar(point(a, d="EL-EE").auc, 5),
                    scalar(point(a, d="LE-LL").auc, 5),
                    scalar(point(a, level="local").auc, 5),
                    scalar(u.ap, 5),
                    pct(u.fpr, 2),
                    pct(u.tpr, 2),
                ]
            )
        b = table(
            [
                "模型",
                "系统 AUC",
                "EL 对 EE",
                "LE 对 LL",
                "局部 AUC",
                "系统 AP",
                "FPR",
                "TPR",
            ],
            rows,
        )
        chart = []
        for ref in CONTRASTS[:2]:
            for d in ("both", "EL-EE", "LE-LL"):
                m = point(ref, d=d)
                chart.append(
                    (
                        "I−" + ref.split("-")[-1][0] + " · " + AXES[d],
                        m.auc,
                        m.auc_lo,
                        m.auc_hi,
                    )
                )
        b += forest(chart, "ΔAUC")
        return b

    tabs = [
        ("合成训练 · 一次", view("syn", "official")),
        ("真实源迁移 · 三次", view("real", "official")),
    ]
    a2 = [("合成训练 · A2", view("syn", "A2")), ("真实源迁移 · A2", view("real", "A2"))]
    h = (
        f"<p>{t['timing']}</p>"
        + hint(
            "此处是同一背景的末段脉冲。EL 的响应相对正常传播晚 3 点，LE 早 3 点。两方向合并后单变量轨迹配平。拆开看，响应的末点编辑量在 0.589 和 1.503 之间互换，单向优势也可能受末点敏感性影响。"
        )
        + deck("tim", tabs)
    )
    h += hint(
        "I、P、N 分别指 Interaction、Pair、Normal。点为系统 AUC 配对差，线为 1,000 次同背景重抽区间。三批各 96 个背景，六个滞后与噪声组合等权。局部知道接收通道。FPR、TPR 使用独立合成正常校准。"
    )
    h += f"<p>{t['transfer']}</p>"
    directional = []
    ribbons = []
    visible = []
    source = load(root, "responses")
    for domain, title in (("syn", "合成"), ("real", "真实源")):
        for arm in MARKS:
            key = dict(
                kind=domain,
                read="official",
                level="system",
                task="timing",
                statistic=arm,
            )
            both, el, le = [
                pick(f, **key, direction=d) for d in ("both", "EL-EE", "LE-LL")
            ]
            if arm == "Interaction":
                joint = both.g_both_positive
                partial = both.g_positive - joint
                rest = 1 - both.g_positive
                assert min(joint, partial, rest) >= 0
                desc = f"两向均正 {pct(joint, 2)}，平均差为正但仅一向正 {pct(partial, 2)}，平均差非正 {pct(rest, 2)}"
                ribbons.append(
                    f'<div class="ribbon"><span>{title}训练</span><div class="stripe" role="img" aria-label="{desc}" title="{desc}"><span style="width:{100 * joint:.6f}%">{pct(joint)}</span><span style="width:{100 * partial:.6f}%">{pct(partial)}</span></div><span>{pct(rest)}</span></div>'
                )
            directional.append(
                [
                    title,
                    arm,
                    scalar(both.g_mean, 5),
                    pct(both.g_positive),
                    pct(both.g_both_positive),
                    scalar(el.g_mean, 5),
                    pct(el.g_positive),
                    scalar(le.g_mean, 5),
                    pct(le.g_positive),
                ]
            )
            s = source.loc[source.kind.eq(domain) & source.arm.eq(arm)].mean(
                numeric_only=True
            )
            visible.append(
                [
                    title,
                    arm,
                    scalar(s.visible_rmse, 5),
                    scalar(s.missing_rmse, 5),
                    scalar(s.slope, 5),
                    pct(s.legal),
                    pct(s.edge_hit, 2),
                ]
            )
    h += (
        '<figure class="legend"><strong>Interaction 在配平时滞任务中的同背景分差</strong><p><i></i>两向均正　<i></i>平均差为正但仅一向正　<i></i>平均差非正</p>'
        + "".join(ribbons)
        + "<figcaption>两向均正要求 EL 高于 EE，且 LE 高于 LL。条长按每个基础背景内的判断比例绘制，右端单列灰色部分的比例。</figcaption></figure>"
    )
    h += details(
        "三种条件的分差及双向胜率",
        table(
            [
                "训练",
                "条件",
                "平均 D",
                "D > 0",
                "两向均正",
                "EL−EE",
                "EL 胜",
                "LE−LL",
                "LE 胜",
            ],
            directional,
        )
        + hint(
            "两向均正在同一基础记录、同一层中统计。配平 AUC 使用所有协调与错位原分数，不能由两个方向的 AUC 直接平均得到。"
        ),
    )
    h += details(
        "合成正常记录的响应与候选识别",
        table(
            [
                "训练",
                "条件",
                "可见 RMSE",
                "不可见 RMSE",
                "响应斜率",
                "边合法",
                "合法时命中",
            ],
            visible,
        )
        + hint(
            "已知生成响应系数为 0.8。分层后分别比较驱动可见或不可见时的误差、可见时的斜率，以及真实发送端及滞后的联合命中率。生成信息只用于事后统计。"
        ),
    )
    h += details(
        "辅助诊断 · 沿用 A2 区间读出",
        deck("aux", a2)
        + hint(
            "同一批冻结预测，使用旧视图可靠性与区间尺度拟合规则，系统取通道最大值。注意协调条件下 FPR。A2 只解释证据利用，部署采用原末点评分及通道平均。"
        ),
    )

    def shift(kind):
        rows = []
        for a in MARKS:

            def z(k, d="both", level="system"):
                return pick(
                    f,
                    kind=kind,
                    read="official",
                    level=level,
                    task=k,
                    statistic=a,
                    direction=d,
                )

            u = z("weak")
            rows.append(
                [
                    a,
                    scalar(u.auc, 5),
                    scalar(z("weak", "positive").auc, 5),
                    scalar(z("weak", "negative").auc, 5),
                    scalar(z("weak", level="local").auc, 5),
                    scalar(u.ap, 5),
                    pct(u.fpr, 2),
                    pct(u.tpr, 2),
                    scalar(z("strong").auc, 5),
                ]
            )
        return table(
            [
                "条件",
                "弱变化 AUC",
                "正向",
                "负向",
                "弱局部",
                "弱 AP",
                "FPR",
                "TPR",
                "正控 AUC",
            ],
            rows,
        )

    h += (
        "<h3>原强度弱变化与持续正控</h3><p>"
        + t["weak"]
        + "</p>"
        + deck("mag", [("合成训练", shift("syn")), ("真实源迁移", shift("real"))])
    )
    h += hint(
        "弱变化为 ±0.35σ × 8，每层 1,024 个背景。正控为 ±1σ × 32，每层取前 96 个背景。σ 为创新噪声标准差。正负方向等权。"
    )
    return h + files(
        ("mechanism_summary.csv", "配对区间与训练离散度"),
        ("mechanisms.csv", "逐次结果"),
        ("mechanism_effects.csv", "逐次配对"),
        ("mechanism_strata.csv", "六层及两方向"),
        ("responses.csv", "响应斜率与选边"),
    )


def name_axis(d, p):
    return display(d) + (" · QUERY" if p == "query" else "")


def public(root, t):
    f = load(root, "main")
    diff = load(root, "paired")
    draws = load(root, "ap_intervals")
    fields = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC", "tpr5"]

    def mainpanel(axes, marks, op=False):
        rows = []
        for d, p in axes:
            for a in marks:
                u = pick(f, arm=a, domain=d, panel=p)
                label = name_axis(d, p)
                if op:
                    rows.append(
                        [
                            label,
                            display(a),
                            pct(u.fpr, 2),
                            pct(u.tpr, 2),
                            pct(u.tpr5, 2),
                        ]
                    )
                else:
                    rows.append(
                        [
                            label,
                            display(a),
                            scalar(u.AP, 5) + " ± " + scalar(u.AP_std, 5),
                            *[scalar(u[k], 5) for k in fields[1:]],
                        ]
                    )
        columns = (
            ["面板", "模型", "源阈值 FPR", "源阈值 TPR", "ROC 上 TPR@5%"]
            if op
            else ["面板", "模型", "AP ± SD", "ROC-AUC", "VUS-PR", "VUS-ROC", "TPR@5%"]
        )
        return table(columns, rows)

    h = "<p>" + t["public"] + "</p>"
    h += deck(
        "main",
        [
            ("公共轴", mainpanel(COHORTS[:4], MARKS)),
            ("隔离 QUERY", mainpanel(COHORTS[4:], MARKS)),
            ("历史参照", mainpanel(COHORTS, PARENT)),
        ],
    )
    h += hint(
        "AP 后为三个训练种子的样本标准差。SMD 在各次训练内先逐机再等权平均 28 台。SKAB 有 34 个可排序片段，先段后文件，33 个文件等权。保留目标正常缩放权限。QUERY 只评价冻结状态，与公共轴部分重叠。历史参照少了本轮 2,000 步。"
    )
    h += "<h3>同预算比较</h3>"

    def delta(comp):
        rows = []
        chart = []
        for d, p in COHORTS:
            u = pick(diff, comparison=comp, domain=d, panel=p)
            m = pick(draws, statistic=comp, domain=d, panel=p, seed="mean")
            assert abs(m.AP - u.AP) < 1e-9
            label = name_axis(d, p)
            chart.append((label, u.AP, m.lo, m.hi))
            rows.append(
                [label, *[color(u[k]) for k in fields], str(int(u.AP_wins)) + "/3"]
            )
        return forest(chart, "ΔAP") + table(
            ["面板", "ΔAP", "ΔROC", "ΔVUS-PR", "ΔVUS-ROC", "ΔTPR@5%", "AP 为正"], rows
        )

    h += deck("pairs", [(sgn(c), delta(c)) for c in CONTRASTS])
    h += hint(
        "点为三种子平均配对差。区间对同一事件与连续 1,536 点正常块赋相同的随机权，2,000 次重抽。事件或正常块不足两组的片段固定。只反映评价背景波动，训练方向另列。"
    )
    h += details(
        "逐次训练的 AP 配对差",
        table(
            ["面板", "比较", "2025", "2026", "2027", "均值", "样本 SD"],
            [
                [
                    name_axis(q.domain, q.panel),
                    sgn(q.comparison),
                    color(q.AP_2025),
                    color(q.AP_2026),
                    color(q.AP_2027),
                    color(q.AP),
                    scalar(q.AP_std, 5),
                ]
                for q in diff.itertuples()
            ],
        ),
    )
    h += "<h3>正常标尺转移</h3><p>" + t["threshold"] + "</p>"
    h += details(
        "独立 HAI 正常阈值下的实际误报与检出",
        mainpanel(COHORTS, MARKS, True)
        + hint(
            "每个模型取 HAI 的 510 个正常窗中第 486 小分数，严格超越才告警。九个模型的校准超越数均为 24（4.71%）。最右列用评价标签定位经验 ROC，不代表部署承诺。"
        ),
    )
    return h + files(
        ("main.csv", "绝对值与波动"),
        ("by_seed.csv", "逐次绝对值"),
        ("paired.csv", "同预算配对"),
        ("effects.csv", "逐次配对"),
        ("ap_intervals.csv", "事件与块区间"),
        ("historical_differences.csv", "历史差"),
        ("normal.csv", "源阈值"),
    )


def devices(root, t):
    dev = load(root, "devices")
    spreads = load(root, "device_summary")
    rows = []
    for d, p in (("SMD", "public"), ("SMD", "query"), ("SKAB", "public")):
        for comp in CONTRASTS[:2]:
            u = pick(spreads, metric="AP", domain=d, panel=p, comparison=comp)
            rows.append(
                [
                    name_axis(d, p),
                    sgn(comp),
                    color(u["mean"]),
                    color(u["median"]),
                    f"{u.wins} / {u.losses}",
                    f"{u.all_up} / {u.all_down}",
                    pct(u.top3) if u.top3 > 0 else "—",
                ]
            )
    h = "<p>" + t["devices"] + "</p>"
    h += table(
        ["面板", "比较", "均值", "中位差", "升 / 降", "三次均升 / 均降", "前三正增量"],
        rows,
    )
    h += hint(
        "按三次平均差计胜负，平局不计入。集中度为前三个正差之和占全部正差的比例，独立于负差。SKAB 单位为文件。"
    )
    bound = math.ceil(dev.AP.abs().max() * 1000) / 1000

    def bars(panel, comp):
        cells = []
        frame = dev.loc[dev.panel.eq(panel) & dev.comparison.eq(comp)].copy()
        assert len(frame) == 28
        for q in sorted(
            frame.itertuples(), key=lambda r: tuple(map(int, r.file.split("-")[-2:]))
        ):
            size = 50 * abs(q.AP) / bound
            left = 50 if q.AP >= 0 else 50 - size
            cls = "pos" if q.AP >= 0 else "neg"
            title = "三次 ΔAP　" + "、".join(
                signed(v) for v in (q.AP_2025, q.AP_2026, q.AP_2027)
            )
            cells.append(
                f'<div class="dev" title="{title}"><span>{safe(q.file)}</span><div class="track"><i class="bar {cls}" style="left:{left:.3f}%;width:{size:.3f}%"></i></div><span class="r">{color(q.AP, 4)}</span></div>'
            )
        return '<div class="devices">' + "".join(cells) + "</div>"

    h += "<h3>全部 SMD 设备的 AP 差</h3>"
    h += deck(
        "smd",
        [
            (("公共" if a == "public" else "QUERY") + " · " + sgn(b), bars(a, b))
            for a in ("public", "query")
            for b in CONTRASTS[:2]
        ],
    )
    h += hint(f"同一横轴 ±{bound:.3f}。居中为零，左负右正。悬停查看三次原始差。")
    return h + files(
        ("devices.csv", "28 台设备"),
        ("device_seed.csv", "逐机逐次"),
        ("skab_files.csv", "SKAB 逐文件"),
        ("device_summary.csv", "全部指标分布"),
        ("by_file.csv", "各模型绝对值"),
    )


def attribution(root, t):
    diag = load(root, "reading")
    events = load(root, "event_summary")
    cases = load(root, "cases")
    levels = load(root, "risk_effects")

    def analysis(c):
        rk = []
        read = []
        risk = []
        labels = []
        for d, p in COHORTS:
            ids = dict(domain=d, panel=p, comparison=c)
            q = pick(diag, **ids)
            e = pick(events, **ids, duration="all")
            a, b = (pick(levels, **ids, group=g) for g in ("clean", "event"))
            label = name_axis(d, p)
            read.append(
                [
                    label,
                    *[
                        color(q[x])
                        for x in ("own_AP", "read_AP", "order_gap", "cosine_gap", "AP")
                    ],
                ]
            )
            rk.append(
                [
                    label,
                    e.events,
                    f"{e.up} / {e.down} / {e.tie}",
                    color(e.delta_rank),
                    color(e.delta_rank_by_length),
                    color(e.normal_side),
                    color(e.event_side),
                    f"{e.read_harm_ref} → {e.read_harm_new}",
                ]
            )
            risk.append(
                [
                    label,
                    color(a.own_mse),
                    color(a.joint_mse),
                    color(b.own_mse),
                    color(b.joint_mse),
                    color(b.direct),
                    color(b.cosine),
                ]
            )
        for q in cases.loc[cases.comparison.eq(c)].itertuples():
            term = {
                "longest": "最长",
                "largest AP increase": "最大正项",
                "largest AP decrease": "最大负项",
            }[q.case]
            labels.append(
                [
                    q.task,
                    term,
                    f"[{q.start}, {q.stop})",
                    q.length,
                    scalar(q.ref_rank),
                    scalar(q.new_rank),
                    color(q.macro_AP_change),
                    color(q.macro_read_change),
                ]
            )
        h = table(
            ["面板", "自身 AP", "读取增量", "取绝对值次序", "余弦项", "正式 ΔAP"], read
        )
        h += hint(
            "每列均为两个训练条件之间的差。先平均五组预测再求绝对偏差，得到同权自身与联合 AP。随后改为逐组先取绝对偏差，最后加入原生余弦项。前四列相加还原正式 ΔAP，分解依赖这个顺序。"
        )
        h += table(
            [
                "面板",
                "事件",
                "升 / 降 / 平",
                "等权 Δ秩",
                "按长度",
                "正常侧",
                "事件侧",
                "读取降秩数",
            ],
            rk,
        )
        h += hint(
            "秩为事件点超过同记录正常末点的比例，平局计半，先在事件内平均。正常侧和事件侧按两种替换顺序平分交互。读取降秩按纯残差联合路径低于同权自身路径计，箭头从对照指向比较臂。"
        )
        h += details(
            "隔离 QUERY 的固定案例",
            table(
                [
                    "记录",
                    "规则",
                    "时间范围",
                    "长度",
                    "对照秩",
                    "比较臂秩",
                    "AP 差贡献",
                    "读取差贡献",
                ],
                labels,
            )
            + hint(
                "沿用 PSM 最长事件及两域 AP 贡献差两端。同一案例可满足两个条件。各事件 AP 贡献按全轴正点精确率及文件权重计算。"
            ),
        )
        h += details(
            "完整正常窗口和异常末点的误差变化",
            table(
                [
                    "面板",
                    "正常自身 MSE",
                    "正常联合 MSE",
                    "异常自身 MSE",
                    "异常联合 MSE",
                    "异常绝对项",
                    "异常余弦项",
                ],
                risk,
            )
            + hint(
                "正数表示误差或相应分数增大。真实标签只用于事后分组，未标注故障通道。"
            ),
        )
        return h

    return (
        "<p>"
        + t["reading"]
        + "</p>"
        + deck("attr", [(sgn(c), analysis(c)) for c in CONTRASTS])
        + "<p>"
        + t["events"]
        + "</p>"
        + files(
            ("reading.csv", "AP 顺序分解"),
            ("risk_effects.csv", "正常与事件误差"),
            ("event_summary.csv", "时长及秩变化"),
            ("events.csv", "完整事件"),
            ("cases.csv", "固定案例"),
            ("events_seed.csv", "各次训练原值"),
        )
    )


def costs(root):
    costs = load(root, "costs")
    elapsed = load(root, "elapsed").iloc[0]
    gpu = costs.loc[costs.resource.eq("gpu"), "process_s"].sum() / 3600
    bank = pick(costs, stage="public_query")
    assets = load(root, "assets")
    real = assets[assets.kind.eq("real")].groupby("arm").seconds.mean()
    return (
        f"<p>四张 A40。真实训练每端点平均耗时为 Normal {real.Normal:.1f} 秒、Pair {real.Pair:.1f} 秒、Interaction {real.Interaction:.1f} 秒。公共和 QUERY 合并前向 {int(bank.scored_windows):,} 个窗口。GPU 作业的计时部分累计 {gpu:.2f} 进程小时，从启动到最后一条真实记录完成评估用时 {elapsed.wall_to_last_record_s / 3600:.2f} 小时。并发时进程计时有重叠。</p>"
        + files(
            ("README.md", "研究结论"),
            ("METHOD.md", "模型、历史区别及文献依据"),
            ("PROTOCOL.md", "事前协议"),
            ("plan.json", "冻结配置"),
            ("REPRODUCTION.md", "复现与全部索引"),
            ("costs.csv", "分阶段计时"),
            ("elapsed.csv", "墙钟"),
            ("inference.csv", "独立回读"),
            ("scores.csv", "评分分片"),
        )
    )


def highlights(root):
    data = load(root, "mechanism_summary")

    def stat(k, x):
        return pick(
            data,
            task="timing",
            kind=k,
            direction="both",
            statistic=x,
            level="system",
            read="official",
        ).auc

    i = stat("syn", "Interaction")
    n = stat("syn", "Normal")
    p = stat("syn", "Pair")
    v = stat("real", "Interaction")
    return f"""<div class="cards">
    <div class="fact neutral">合成训练 · 时滞系统 AUC<b>{scalar(i, 5)}</b><small>Normal {scalar(n, 5)}，Pair {scalar(p, 5)}</small></div>
    <div class="fact warn">合成训练 · 相对 Pair 的 AUC 差<b>{signed(i - p, 5)}</b><small>相对 Normal {signed(i - n, 5)}</small></div>
    <div class="fact neutral">真实源迁移 · 时滞系统 AUC<b>{scalar(v, 5)}</b><small>Normal {scalar(stat("real", "Normal"), 5)}，Pair {scalar(stat("real", "Pair"), 5)}</small></div>
    </div>"""


JS = """
document.body.classList.add("interactive");
for(const el of document.querySelectorAll('.deck')){
 const buttons=Array.from(el.querySelectorAll(':scope > .tabs button'));
 const activate=b=>buttons.forEach(tab=>{
   const selected=tab===b;
   tab.setAttribute('aria-pressed',String(selected));
   document.getElementById(tab.getAttribute('aria-controls')).hidden=!selected;
 });
 buttons.forEach(tab=>tab.addEventListener('click',()=>activate(tab)));
 activate(buttons[0]);
}
let closed=[];
window.addEventListener('beforeprint',()=>{closed=Array.from(document.querySelectorAll("details:not([open])"));closed.forEach(t=>t.open=true);});
window.addEventListener('afterprint',()=>closed.forEach(t=>t.open=false));
"""


def render(root):
    texts = notes(root)
    css = Path(__file__).with_suffix(".css").read_text(encoding="utf-8")
    groups = [
        ("design", "设计", "同一近时四格，改变监督次序", intro(texts) + training(root)),
        (
            "source",
            "源任务",
            "换一个背景，交叉窗的分数仍高于正常窗吗？",
            source_table(root, texts),
        ),
        (
            "mechanism",
            "动态迁移",
            "末段错位能否在两个方向上都被检出？",
            mechanism(root, texts),
        ),
        ("public", "真实检测", "三种子真实检测与阈值迁移", public(root, texts)),
        ("devices", "逐机", "哪些设备获益？", devices(root, texts)),
        ("events", "读取与事件", "排名差异来自联合读取吗？", attribution(root, texts)),
        (
            "choice",
            "方法决定",
            "训练目标选择",
            f'<div class="call">{texts["decision"]}</div><p>{texts["next"]}</p><h3>计算与复现</h3>'
            + costs(root),
        ),
    ]
    nav = "".join(f'<a href="#{k}">{v}</a>' for k, v, _, _ in groups)
    sections = "".join(
        section(i, k, title, body) for i, (k, _, title, body) in enumerate(groups, 1)
    )
    title = "配平交互监督能否改善动态关联检测？"
    output = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · Time</title><style>{css}</style></head><body>
<header><div class="wrap"><div class="byline">TIME　/　NORMAL　·　PAIR　·　INTERACTION</div>
<h1>{title}</h1><p>{texts["lead"]}</p></div></header>
<nav aria-label="章节"><div class="wrap">{nav}</div></nav>
<main class="wrap">{highlights(root)}{sections}</main>
<footer class="wrap">近时对应监督研究　·　12 个同预算端点　·　开发数据上的配对评价　·　图表可离线阅读</footer>
<script>{JS}</script></body></html>
"""
    (root / "report.html").write_text(output, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DOC)
    render(parser.parse_args().root)
