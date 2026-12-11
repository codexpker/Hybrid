"""Write a bounded interpretation of complete matched panels using their sealed metrics."""
import pandas as pd

from range_c_paper_supplement import WORK, METRICS


def interpret():
    paired=pd.read_csv(WORK/"target_paired_summary.csv")
    prose=["# 当前整组判断","## 第一组，完整方法与外部方法",
           "C 相对完整 MMA 的公共四指标增量在 PSM 和 SMD 的三个种子重复。SWaT 存在代价，官方 TimeRadar 在 PSM/SWaT 的 AP 更高，目标正常训练 LEFT 在 PSM/SMD 更高。新增三个作者架构按已登记目标正常方案和单种子呈现。",
           "恢复的多源 LEFT 适配银行提供了完整 SMD28 的外部参照。其三域同索引结果与当前 C 分列时间可用性、模型宽度和源训练权限。LEFT 离线每块分数最多晚 191 点可用，不能据此裁定实时报警优劣。",
           "## 第二组，同版目标学习和两阶段训练",
           "已封存三种子 C-U−S 的 AP 均值在 PSM、SWaT、SMD 分别为 −0.0136、+0.0003、+0.0139。SMD 的 U 净收益已重复，PSM 未超过同曝光 S。"]
    def values(row):
        return " / ".join(f"{row[m]:+.4f}" for m in METRICS)
    order="数值按 AP、ROC-AUC、VUS-PR、VUS-ROC 排列。"
    prose.append(order)
    for d in ["PSM","SWaT","SMD"]:
        rows=paired[paired.domain==d]
        normal=rows[rows.panel=="PUBLIC"].set_index("contrast")
        few=rows[rows.panel=="QUERY"].set_index("contrast")
        sentences=[f"**{d}**"]
        for method in ["MMA","Ours"]:
            key=method+" N source init minus random init"
            if key in normal.index:
                sentences.append(f"{method} 的目标单独正常训练中，源初始化减随机初始化的公共四指标为 {values(normal.loc[key])}。")
            else:
                sentences.append(f"{method} 的正常训练完整三种子和设备分母尚未齐备。")
        for label,key in [
            ("C 的事件 F 相对自身 Z","C-F minus C-Z"),
            ("C 的事件监督相对正常支持续训","C-F minus C-normal_support"),
            ("C-F 相对完整 MMA-F","C-F minus A-F"),
            ("C 的源初始化 F 相对匹配随机初始化 F","C-F minus C-scratch_F")]:
            if key in few.index:
                sentences.append(f"{label}的四指标为 {values(few.loc[key])}。")
            else:
                sentences.append(f"{label}仍等待固定合格组的完整重复。")
        prose.append(" ".join(sentences))
    concentration=WORK/"fewshot_concentration.csv"
    if concentration.exists():
        frame=pd.read_csv(concentration)
        for key in ["C-F minus C-normal_support","C-F minus A-F","C-F minus C-scratch_F"]:
            q=frame[(frame.contrast==key)&(frame.metric=="AP")]
            if q.empty:
                continue
            row=q.iloc[0]
            prose.append(f"SMD10 的 {key} 先按设备平均三个种子，AP 中位差 {row['median']:+.4f}，"
                         f"{int(row.wins)} 台提高、{int(row.ties)} 台持平、{int(row.losses)} 台下降，"
                         f"最大设备占正差总和 {100*row.largest_positive_share:.1f}%。")
    prose+=["固定事件重复刻画给定支持事件下的训练随机性。事件监督和源初始化的差分别回答不同问题。",
            "## 第三组，结构和机制",
            "表三保留八种结构的绝对成绩、三种子标准差、配对差及全部 SMD28 设备。范围恢复相对加法读取的重复 AP 增量可以保留；坐标、跨变量和 lag 的效应按指标和域分别解释。组内绑定在有限公开与平台任务上的增量，尚未转化为原八点 0.35σ 弱变化或配平额外延迟的可靠系统判别。",
            "相同可比较集合内，历史相关把真实候选排第一，注意力在 lag 4/8/16 的首位率分别为 0%、3.57%、0%。已知正常生成关系参照揭示任务中仍有可用信息，其额外生成知识需要单列。",
            "## 论文贡献与剩余范围",
            "完整 C 的重复公共检测与 SMD 混合适配证据支持继续以该模型组织方法稿。跨域初始化收益、少事件迁移稳定性和原弱异常、滞后选择性的边界必须同时保留。公开目标与机制银行均已有开发暴露，当前证据没有独立阈值下的真实报警保证。",
            "[三张主表](tables/main_tables.pdf) · [状态和四指标配对](STATUS.md) · [权重、初态和计划身份](asset_inventory.csv) · [LEFT 外部适配](left/RESULTS.md)"]
    (WORK/"JUDGMENT.md").write_text("\n\n".join(prose)+"\n",encoding="utf-8")


if __name__=="__main__":
    interpret()
