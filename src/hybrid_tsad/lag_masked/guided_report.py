"""Rebuild all research tables and the offline HTML from full-precision CSV."""

import html
import sys
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC"]
ORDER = ["frozen", "B0", "B1", "B2", "regression", "oracle"]


def aggregate(d, columns, measures):
    return d.groupby(columns, as_index=False)[measures].mean()


def repeat(x, keys, values):
    grouped = x.groupby(keys)
    return pd.concat(
        [
            grouped[values].mean(),
            grouped[values].std().add_suffix("_sd"),
            grouped.size().rename("runs"),
        ],
        axis=1,
    ).reset_index()


def real(root, d):
    d["domain"] = d.task.where(~d.task.str.startswith("machine"), "SMD")
    dims = ["domain", "arm", "seed", "mode", "panel", "permission", "read"]
    m = aggregate(d, dims, METRICS + ["fpr", "tpr"])
    m["devices"] = d.groupby(dims).size().values
    m.to_csv(root / "domains.csv", index=False)
    rep = repeat(
        m.query("arm=='C'"), [v for v in dims if v != "seed"], METRICS + ["fpr", "tpr"]
    )
    rep.to_csv(root / "c_repeats.csv", index=False)
    paired = []
    key = ["task", "domain", "panel"]
    allrows = {
        (a, b, c, e): v.set_index(key)[METRICS]
        for (a, b, c, e), v in d[d.seed == 2025].groupby(
            ["arm", "mode", "permission", "read"]
        )
    }

    def match(tag, a, b):
        if a not in allrows or b not in allrows:
            return
        t = (allrows[a] - allrows[b]).dropna()
        paired.append(t.reset_index().assign(contrast=tag))

    def src(a, r="official", stage="Z"):
        return (a, stage, "archive" if a == "C_archived" else "source", r)

    for arm in ["C", "B1", "B2", "B1time", "B2time"]:
        for r in ["official", "A0", "channel", "A1", "A2"]:
            if arm != "C":
                match(f"{arm} − C / {r}", src(arm, r), src("C", r))
            if arm == "B2":
                match(f"B2 − B1 / {r}", src(arm, r), src("B1", r))
            if arm.endswith("time"):
                match(f"{arm[:2]} − time / {r}", src(arm[:2], r), src(arm, r))
            if r != "official":
                match(f"{arm} / {r} − official", src(arm, r), src(arm))
                match(
                    f"{arm} / {r} target − source", (arm, "Z", "target", r), src(arm, r)
                )
    for arm in ["C_archived", "B1", "B2"]:
        for r in ["official", "A0", "A1", "A2", "channel"]:
            for j in ["Z", "S"]:
                match(f"{arm} / {r} / U − {j}", src(arm, r, "U"), src(arm, r, j))
            if arm != "C_archived":
                match(
                    f"{arm} U / {r} − C U official",
                    src(arm, r, "U"),
                    src("C_archived", "official", "U"),
                )
    if paired:
        pairs = pd.concat(paired, ignore_index=True)
        pairs.to_csv(root / "contrasts.csv", index=False)
        agg = pairs.groupby(["domain", "panel", "contrast"])[METRICS].mean()
        g = pairs.groupby(["domain", "panel", "contrast"]).AP
        agg["units"] = g.size()
        agg["wins"] = g.apply(lambda x: (x > 0).sum())
        agg["median"] = g.median()
        agg["top3_gain_fraction"] = g.apply(
            lambda x: x.nlargest(3).clip(lower=0).sum() / x.clip(lower=0).sum()
            if x.max() > 0
            else np.nan
        )
        agg.reset_index().to_csv(root / "effects.csv", index=False)
    return m


def synthetic(root):
    def rd(n):
        return pd.read_csv(root / (n + ".csv"))

    pred = rd("prediction")
    weak = rd("weak").query("bank=='confirm' and sign=='both'")
    timing = rd("timing")
    loc = rd("location").query("bank=='confirm'")
    loc["alarm_driver_share"] = loc.groupby(
        ["arm", "seed", "read"]
    ).driver_alarm.transform("sum") / loc.groupby(
        ["arm", "seed", "read"]
    ).alarms.transform("sum")
    tests = [
        (
            "learning",
            pred,
            ["arm"],
            [
                "visible_rmse",
                "missing_rmse",
                "gain",
                "legal",
                "pair",
                "sender",
                "delay",
            ],
        ),
        (
            "detection",
            weak,
            ["arm", "read", "level"],
            ["auc", "ap", "fpr", "tpr", "net", "tpr5"],
        ),
        (
            "attribution",
            loc,
            ["arm", "read"],
            ["driver_top", "alarm_driver_share", "localized"],
        ),
        (
            "delay",
            timing,
            ["arm", "read", "level", "bank"],
            ["auc", "ap", "interaction", "early", "late", "win"],
        ),
    ]
    for name, d, keys, measures in tests:
        a = aggregate(d, keys + ["seed"], measures)
        repeat(a, keys, measures).to_csv(root / (name + ".csv"), index=False)
    noise = aggregate(weak, ["arm", "read", "level", "seed", "noise"], tests[1][3])
    repeat(noise, ["arm", "read", "level", "noise"], tests[1][3]).to_csv(
        root / "noise.csv", index=False
    )


def build(root):
    synthetic(root)

    def rd(n):
        return pd.read_csv(root / (n + ".csv"))

    full = rd("real")
    m = real(root, full)
    p = rd("learning").set_index("arm").reindex(ORDER).reset_index()
    w = rd("detection")
    d = rd("delay")
    parts = [
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>可见关系与条件残差 · Hybrid</title><style>
    body{margin:0;color:#152f39;font:16px/1.68 system-ui,"Microsoft YaHei",sans-serif;background:#eef2ef}
    article{max-width:1160px;margin:auto;background:white;padding:4vw}
    header{border-top:7px solid #036f69;border-bottom:1px solid #b1c1ba;padding:24px 0}
    h1{font-size:clamp(24px,3.3vw,40px);line-height:1.25;margin:10px 0}
    h2{margin:40px 0 10px;padding-top:18px;border-top:1px solid #99b6b0;font-size:23px}
    a,summary,b{color:#056760}a{margin-right:13px}
    .num{color:#a0552b;font-weight:600;letter-spacing:.1em}
    .box{background:#edf6f4;padding:10px 20px;border-left:4px solid #036f69;margin-top:24px}
    .grid{overflow:auto;max-height:640px}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
    td,th{padding:6px 8px;text-align:right;border-bottom:1px solid #d5e1dd;white-space:nowrap}
    td:first-child,th:first-child{text-align:left}th{background:#143c44;color:white;position:sticky;top:0}
    tbody tr:nth-child(even){background:#f4f7f5}details{margin:18px 0}summary{cursor:pointer;font-weight:bold}
    @media print{.grid{max-height:none;overflow:visible}table{font-size:9px}article{padding:0}tr{break-inside:avoid}}
    </style><article><header><span class="num">HYBRID　/　04</span>
    <h1>从可见的发送信号到系统异常证据</h1>
    <nav><a href="#pred">关系学习</a><a href="#weak">微弱变化</a><a href="#timing">配平时滞</a><a href="#real">公开数据</a><a href="#transfer">混合学习</a><a href="#tools">复现</a></nav></header>"""
    ]
    add = parts.append

    def section(tag, title):
        add(f'<h2 id="{tag}">{title}</h2>')

    def para(text):
        add("<p>" + html.escape(text) + "</p>")

    def table(data, cols=None, detail=None):
        if detail:
            add("<details><summary>" + html.escape(detail) + "</summary>")
        if cols:
            data = data[cols.split()]
        add(
            '<div class="grid">'
            + data.to_html(
                index=False, border=0, na_rep="—", float_format=lambda v: f"{v:.5f}"
            )
            + "</div>"
        )
        if detail:
            add("</details>")

    for title, body in read_notes(root):
        if title == "摘要":
            add('<div class="box">' + html.escape(body) + "</div>")
    section("pred", "01　关系识别与条件预测")
    para(
        "每个窗口重新排列四对变量。模型在两端共同可见的前 160 点估计带截距回归和相关强度。B1 用接收变量特异的注意力偏置引导时频读取，B2 在拟合支持范围内直接混合发送端预测。冻结模型是原 C，B0 是第三轮同预算正常续训。所有合成网络各三个训练重复。回归和已知生成关系参照各计算一次。"
    )
    table(
        p,
        "arm visible_rmse visible_rmse_sd missing_rmse gain gain_sd legal sender delay pair runs",
    )
    para(
        "前两项误差按跟随点需要的发送值是否可见分层。斜率以真实驱动为横轴，生成值为 0.8。legal 为末片对应候选合法比例。后三项是给定候选合法时，隐藏接收端末片四频带等权注意力在非自身候选中首位命中发送变量、滞后、两者的比例。注意力命中不保证预测响应。"
    )
    table(
        rd("models").query("role=='synthetic'"),
        "arm seed step seconds mix guide",
        "逐次选点与学习参数",
    )
    table(
        rd("prediction"),
        "arm seed lag noise visible_rmse missing_rmse gain visible pair",
        "按噪声、滞后与训练重复拆分",
    )
    section("weak", "02　未知异常位置与方向的末八点偏移")
    para(
        "0.35 倍创新标准差。每层 1024 个独立确认背景，各含原轨迹和正负成对编辑。各方向半权，正常和异常总权相同。六层等权宏平均。区间读出扫描 1、2、4、8、16、32 点的双侧累积偏离及全部变量。official 沿用原末点分数，abs 只取末点绝对残差，A0 共用尺度，channel 使用接收变量可见水平和波动，A1 加关系可靠性，A2 再按视图估计精度加权。"
    )
    table(w.query("level=='system'"), "arm read auc auc_sd ap fpr tpr net tpr5")
    para(
        "每个方法用独立正常系统分数的 95% 顺序统计量定阈。net 为检出率减实测误报率。tpr5 由 ROC 在 5% 处插值，仅用于同误报诊断。"
    )
    table(
        w.query("level=='local'"),
        "arm read auc ap fpr tpr net tpr5",
        "仅解释用的已知接收端结果",
    )
    table(
        rd("noise").query("level=='system'"),
        "arm read noise auc fpr tpr net tpr5",
        "分别核对低噪声和高噪声",
    )
    table(
        rd("attribution"),
        "arm read driver_top alarm_driver_share localized",
        "正常首位、正常报警中驱动占比、编辑后定位命中率",
    )
    section("timing", "03　仅改变相对时序")
    para(
        "EE、LL 为合法早发早随与晚发晚随。EL、LE 只交换跟随波形。系统按破坏与合法两组计算平衡 AUC。交互量为 EL + LE − EE − LL 的平均值，正值倾向于给失配更高分，量纲随读出变化。early 单列 EL 对 EE，late 单列 LE 对 LL。每个条件 96 个背景，新记录沿用原生成假设。"
    )
    table(
        d.query("bank==2 and level=='system'"),
        "arm read auc auc_sd ap interaction early late win",
    )
    table(
        d,
        "arm read bank level auc ap interaction early late",
        "两份历史记录与新抽样，含局部诊断",
    )
    table(
        rd("paired").query("read=='A2' and baseline=='A0' and arm==reference"),
        "experiment arm metric difference low high",
        "A2 相对 A0 的配对差及背景层面 95% 区间",
    )

    section("real", "04　公开检测与跨域校准")
    para(
        "沿用公共轴。输入归一化继承各域既有正常统计权限。source 表示仅用源正常空隙拟合读出与阈值，target 表示另用该目标合法正常前缀。目标标尺与源标尺在相同模型预测上分别计算。FPR、TPR 是端点标签下的记录比例，源标尺不会自动保证目标误报。"
    )
    public = m.query(
        "panel=='public' and mode=='Z' and seed==2025 and arm!='C_archived'"
    )
    table(
        public.query("permission=='source' and read in ['official','A2']"),
        "domain arm read devices AP ROC_AUC VUS_PR VUS_ROC fpr tpr",
    )
    table(
        rd("c_repeats").query("panel=='public'"),
        "domain permission read AP AP_sd ROC_AUC VUS_PR VUS_ROC fpr tpr runs",
        "原冻结模型三次重复，含额外目标正常标尺",
    )
    table(
        public,
        "domain arm permission read devices AP ROC_AUC VUS_PR VUS_ROC fpr tpr",
        "全部读出与额外目标正常权限",
    )
    section("transfer", "05　同一隔离 QUERY 上的目标学习")
    para(
        "真实新结构用 2025 训练。按两域正常 SELECT 原生目标最低确定唯一后续结构。共享源续训 S 与混合无标签 U 各 2000 步，U 只多目标项。每个端点用相同来源的正常记录重新拟合标尺。SMD 每台先独立算指标，再等权汇总。历史 C 以原读出单列。"
    )
    table(
        m.query(
            "panel=='query' and seed==2025 and permission!='target' and read in ['official','A2'] and not (arm=='C')"
        ),
        "domain arm mode read devices AP ROC_AUC VUS_PR VUS_ROC",
    )
    effects = rd("effects")
    table(
        effects[
            (effects.panel == "query")
            & effects.contrast.str.contains("U − ")
            & effects.contrast.str.contains("A2|official")
        ],
        "domain contrast AP ROC_AUC VUS_PR VUS_ROC median wins units",
    )
    table(
        effects.query("panel=='public'"),
        "domain contrast AP ROC_AUC VUS_PR VUS_ROC median wins units",
        "结构、读出与纯时域对照配对差",
    )
    for title, body in read_notes(root):
        if title != "摘要":
            add("<h3>" + html.escape(title) + "</h3>")
            para(body)
    section("tools", "06　数据与复现")
    para(
        "实验为研发比较。真实三个域及原机制银行已有开发暴露。新合成确认集只复验相同生成假设。所有时间窗在末点发布。配对区间固定已训练权重，按背景聚类，用 AUC 的正负样本联合影响函数和成对报警差估计标准误。离散度列为训练重复的样本标准差。"
    )
    table(
        rd("models").query("role=='real'"),
        "arm stage step seconds mix",
        "训练预算与实际耗时",
    )
    add('<a href="PROTOCOL.md">固定协议</a><a href="README.md">运行与方法说明</a>')
    for path in sorted(root.glob("*.csv")):
        add(f'<a href="{path.name}">{path.name}</a>')
    add("</article></html>")
    (root / "report.html").write_text("\n".join(parts), encoding="utf-8")


def read_notes(root):
    text = (root / "FINDINGS.md").read_text(encoding="utf-8-sig")
    for item in text.split("## ")[1:]:
        yield item.strip().split("\n", 1)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
