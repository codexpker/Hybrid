"""Standalone report from paired tables. No remote assets or copied paper."""

from html import escape
import pandas as pd
import numpy as np
from .time_adapt_tables import data, DOC, MET, SEEDS
from .generic_report import links, table


def fmt(x):
    return "—" if pd.isna(x) else f"{x:.5f}"


def delta(x):
    return "—" if pd.isna(x) else f"{x:+.5f}"


def panels():
    main = data("main").set_index(["domain", "stage"])
    eff = data("paired").set_index(["domain", "pair"])
    rows = []
    for d in ["PSM", "SMD"]:
        for k in ["Z", "S", "U", "U-S", "U-Z", "S-Z"]:
            v = (main if len(k) == 1 else eff).loc[d, k]
            rows.append(
                [d, k.replace("-", "−")]
                + [
                    (delta if len(k) > 1 else fmt)(v[m + "_mean"])
                    + "<small> ± "
                    + fmt(v[m + "_std"])
                    + "</small>"
                    for m in MET
                ]
            )
    return table(
        ["域", "状态", "AP", "ROC-AUC", "VUS-PR", "VUS-ROC", "TPR@5%"],
        rows,
        "均值 ± 训练种子样本标准差。SMD 先在各设备配对再等权汇总 28 台。经验 ROC 上的 TPR@5% 使用标签，仅用于排名评价。",
    )


def runs():
    x = data("by_seed").set_index(["domain", "seed", "stage"])
    rows = []
    for d in ["PSM", "SMD"]:
        for s in SEEDS:
            z, b, u = [x.loc[d, s, k].AP for k in "ZSU"]
            rows.append([d, s, *map(fmt, (z, b, u)), delta(u - b), delta(u - z)])
    return table(
        ["域", "种子", "Z", "S", "U", "U−S", "U−Z"],
        rows,
        "全部为隔离 QUERY 的正式 AP。",
    ) + links(
        {
            "main.csv": "主表与范围",
            "metrics.csv": "分设备原值",
            "effects.csv": "逐次配对差",
            "paired.csv": "配对均值与范围",
            "context.csv": "历史参照",
            "by_seed.csv": "逐次检测",
        }
    )


def forest():
    df = data("SMD")
    w = max(0.01, np.ceil(df[list(map(str, SEEDS))].abs().max().max() * 100) / 100)

    def scale(a):
        return 510 + 266 * a / w

    body = [
        '<div class="plot"><svg role="img" aria-label="每台机器三次配对 AP 差和平均值" viewBox="0 0 1040 910">'
    ]

    def text(x, y, t, end="middle", color="#234254"):
        body.append(
            f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{end}">{t}</text>'
        )

    text(15, 23, "设备", "start")
    for a in np.linspace(-w, w, 5):
        text(scale(a), 23, f"{a:+.3f}")
        body.append(
            f'<path d="M{scale(a)} 30V881" stroke="{("#538899" if a == 0 else "#d9e5e6")}"/>'
        )
    text(910, 23, "均值", "end")
    text(1022, 23, "提高次数", "end")
    for i, r in df.reset_index(drop=True).iterrows():
        y = 51 + 30 * i
        text(15, y + 5, r.task, "start")
        x = r[list(map(str, SEEDS))].to_numpy(float)
        color = "#007466" if r.delta >= 0 else "#be4f30"
        body.append(
            f'<path d="M510 {y}H{scale(r.delta)}" stroke="{color}" stroke-width="9" opacity=".25"/>'
        )
        body.append(
            f'<path d="M{scale(min(x))} {y}H{scale(max(x))}" stroke="#647a84" stroke-width="1.4"/>'
        )
        for j, c in enumerate(("#155fa0", "#c16c13", "#7d4989")):
            body.append(
                f'<circle cx="{scale(x[j])}" cy="{y + (j - 1) * 6}" r="4.4" fill="{c}"/>'
            )
        text(910, y + 5, delta(r.delta), "end", color)
        text(1022, y + 5, str(int(r.wins)) + " / 3", "end")
    return (
        "".join(body)
        + '</svg></div><p class="note">从上到下按平均 AP 增量排列。每台设备的蓝、橙、紫点依次代表 2025、2026、2027。浅色柱从零延伸到均值。</p>'
    )


def smd():
    f = data("spread").query("pair=='U-S' and metric=='AP'")
    rows = [
        [
            r.seed,
            delta(r.avg),
            delta(r.median),
            f"{r.wins} / {r.ties} / {r.losses}",
            f"{r.top3:.1%}",
            r.contributors.replace("machine-", ""),
        ]
        for r in f.itertuples()
    ]
    return (
        table(
            ["种子", "平均差", "中位差", "胜 / 平 / 负", "前三占比", "正增量前三台"],
            rows,
            "avg 先对每台取三次均值。分母为全部正增量之和。",
        )
        + forest()
        + links(
            {
                "SMD.csv": "28 台明细",
                "device_pairs.csv": "三组配对",
                "spread.csv": "五指标集中度",
                "devices.csv": "设备特征",
                "associations.csv": "设备秩相关",
            }
        )
    )


def risks():
    df = data("risk_summary")
    rows = []
    for d in ["PSM", "SMD"]:
        for g, label in [("clean", "全窗正常"), ("event", "窗末落在事件内")]:
            for k in "ZSU":
                r = df[(df.domain == d) & (df.group == g) & (df.stage == k)].iloc[0]
                rows.append(
                    [d, label, k]
                    + [
                        fmt(r[v + "_mean"])
                        for v in [
                            "own2",
                            "joint2",
                            "G",
                            "G_median",
                            "official",
                            "p50",
                            "p99",
                        ]
                    ]
                )
    return table(
        [
            "域",
            "位置",
            "状态",
            "自身 MSE",
            "联合 MSE",
            "平均 G",
            "中位 G",
            "分数均值",
            "P50",
            "P99",
        ],
        rows,
        "误差取各视图预测平均后的末点残差平方，再对通道取均值。G 为自身 MSE 减联合 MSE。分位数在设备内求取。P99 描述分布，不代表误报率。",
    )


def reading():
    a = data("main")
    return table(
        [
            "域",
            "状态",
            "own AP",
            "joint AP",
            "读取 AP 差",
            "事件等权 Δ秩",
            "按时长 Δ秩",
            "正式 AP",
        ],
        [
            [
                r.domain,
                r.stage,
                fmt(r.own_AP_mean),
                fmt(r.joint_AP_mean),
                delta(r.read_AP_mean),
                delta(r.read_rank_mean),
                delta(r.read_rank_weighted_mean),
                fmt(r.AP_mean),
            ]
            for r in a.itertuples()
        ],
        "own 为同权旁路。两项纯残差先平均预测再取绝对值。正式分数逐视图计算绝对项及余弦项后平均，两种差异同时存在。",
    )


def cases():
    f = (
        data("event_summary")
        .query("pair=='U-S' and domain=='PSM'")
        .sort_values("official_rank")
    )
    rows = []
    for r in pd.concat([f.head(4), f.tail(4)]).itertuples():
        rows.append(
            [f"[{r.start}, {r.end})", r.length]
            + [
                delta(getattr(r, k))
                for k in [
                    "official_rank",
                    "normal_change",
                    "event_change",
                    "absolute",
                    "cosine",
                    "G",
                ]
            ]
        )
    return table(
        ["PSM 事件", "点数", "Δ秩", "正常侧", "事件侧", "Δ绝对项", "Δ余弦项", "ΔG"],
        rows,
        "按三种子平均 U−S 事件百分秩差，展示两端各四段。索引沿用原始测试流。针对相同事件和正常参考分布，平均两种替换顺序的边际秩变化。",
    ) + links(
        {
            "events.csv": "全部事件",
            "event_pairs.csv": "事件配对",
            "event_summary.csv": "事件三次均值",
            "monitors.csv": "适配监测",
            "risk.csv": "全部风险",
            "risk_pairs.csv": "误差配对",
        }
    )


def stress():
    f = data("sensitivity_summary")
    rows = []
    for r in f.itertuples():
        rows.append(
            [r.domain, f"{r.rate}%"]
            + [
                fmt(getattr(r, c + "_mean"))
                for c in ["clean_joint2", "clean_G", "event_joint2", "AP", "ROC_AUC"]
            ]
            + [f"{r.diff_AP_mean:+.7f}", f"{r.final_from_clean_mean:.6f}"]
        )
    return table(
        [
            "域",
            "污染",
            "正常 MSE",
            "正常 G",
            "事件 MSE",
            "网格 AP",
            "网格 ROC",
            "对 0% ΔAP",
            "参数距离",
        ],
        rows,
        "同一真实第 1995 步起点，末五步 80 窗中替换 0、4、8、16 或 24 个。沿用同一设备槽、遮挡、源项和 Adam 状态。污染指全足迹含标注异常。参数距离为末端与同起点 0% 副本之间的欧氏距离。网格按时间等距取 PSM 8192、SMD 每台 1024 点。",
    ) + links(
        {
            "sensitivity.csv": "逐种子敏感性",
            "controlled.csv": "受控逐机",
            "movement.csv": "逐步位移",
            "replays.csv": "原轨迹回放",
            "equivalence.json": "回放一致性",
            "updates.csv": "正式模型变化",
            "log_context.csv": "记录步上下文",
            "input_energy.csv": "曝光能量",
        }
    )


def render():
    v = dict(
        line.split("=", 1)
        for line in (DOC / "findings.txt").read_text(encoding="utf8").splitlines()
        if line
    )

    def p(key):
        return "<p>" + escape(v[key]) + "</p>"

    parts = [
        (
            "检测结果",
            "独立 QUERY 上，目标数据带来了什么？",
            p("transfer") + panels() + runs() + p("history"),
        ),
        ("设备分布", "SMD 的收益和损失分布在哪里？", p("smd") + smd()),
        (
            "事件与读取",
            "正常误差和事件排序如何共同变化？",
            p("normal") + risks() + p("read") + reading() + p("events") + cases(),
        ),
        (
            "污染敏感性",
            "混合训练是否吸收了异常？",
            p("exposure") + p("replay") + stress() + p("drift"),
        ),
        (
            "研发决定",
            "下一阶段的目标适配选择",
            p("choice")
            + p("cost")
            + links(
                {
                    "PROTOCOL.md": "实验定义",
                    "REPRODUCTION.md": "复现入口",
                    "training.csv": "损失轨迹",
                    "models.csv": "权重身份",
                    "weights.json": "推理权重",
                    "banks.csv": "评分索引",
                    "inputs.json": "数据和计划",
                    "README.md": "结果索引",
                }
            ),
        ),
    ]
    nav = "".join(
        f'<a href="#p{i}">{name}</a>' for i, (name, _, _) in enumerate(parts, 1)
    )
    body = "".join(
        f'<section id="p{i}"><h2><b>0{i}</b>{title}</h2>{text}</section>'
        for i, (_, title, text) in enumerate(parts, 1)
    )
    html = (
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Time-G 的混合目标学习</title><style>
    *{box-sizing:border-box}body{margin:0;background:#f0f4f4;color:#153647;font:16px/1.82 "Segoe UI","Microsoft YaHei",sans-serif}main,header>div,nav>div{width:min(1140px,94vw);margin:auto}header{background:#113449;color:white;padding:38px 0 24px}header p{max-width:940px;font-size:18px;color:#e5f1f5}header strong,b{color:#83dcd1;letter-spacing:2px}h1{font-size:clamp(25px,4vw,40px);margin:8px 0}nav{position:sticky;top:0;background:white;border-bottom:1px solid #ccdade}.links,nav div{display:flex;gap:5px 24px;flex-wrap:wrap;padding:12px 0}a{color:#006963;text-decoration:none;font-weight:600}a:hover{text-decoration:underline}section{background:white;padding:clamp(14px,3vw,32px);border:1px solid #d5e2e3;border-radius:12px;margin:20px auto;scroll-margin-top:125px}h2{margin:0 0 16px;font-size:23px;line-height:1.45}b{color:#00756f;margin-right:14px}.scroll,.plot{overflow:auto}table{border-collapse:collapse;text-align:right;white-space:nowrap;border-block:2px solid #254756;font:14px/1.64 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums;width:100%}th,td{padding:8px;border-bottom:1px solid #d6e0e3}td:first-child,th:first-child{text-align:left}tr:hover,th{background:#ecf5f5}tr:has(td:nth-child(2):is(:last-child)){color:inherit}svg{width:100%;min-width:740px;font-size:15px}.note,.links,small,footer{font-size:14px;color:#506975}small{font-size:12px}footer{padding-bottom:32px}@media print{nav,.links{display:none}.scroll,.plot{overflow:visible}table,small{font-size:9px}td,th{padding:3px}tr,svg{break-inside:avoid}section{border:none;padding:0}body{background:white}}
    </style><header><div><strong>HYBRID　／　混合无标签目标域适配</strong><h1>Time-G 的跨域检测与目标学习</h1>"""
        + p("lead")
        + "</div></header><nav><div>"
        + nav
        + "</div></nav><main>"
        + body
        + "<footer>训练重复三次 · 同一历史开发数据 · 仅按正常统计缩放 · 统一五组遮挡、窗末发布 · 源侧 Generic</footer></main></html>"
    )
    (DOC / "report.html").write_text(html, encoding="utf8")


if __name__ == "__main__":
    render()
