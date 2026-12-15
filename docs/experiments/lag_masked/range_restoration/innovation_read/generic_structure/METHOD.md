# 后续研发主结构 · Time-G

选择同一时域多滞后读取结构用于后续研究。所有域统一采用下文的零阶坐标，保留独立 Own 和输入条件化 FrFT 作匹配对照。Generic 只在正常训练选权后作为源侧辅助任务。真实混合适配的验证结果仍归于原有模型。

![遮挡、共享历史项、可选读取和检测出口](architecture.svg)

## 信息和预测

系统只在 192 点窗口末端发分。每个通道 12 个连续的 16 点 patch，每组一半遮挡和对应的互补视图。用 \(a_{it}\in\{0,1\}\) 表示当前视图可见性，窗外为零。原输入保持已有标准化。所有预测仅使用该视图的可见点。原始真值只在形成监督和局部检测证据时使用。

先估计过去对自身的线性解释，另用单变量 MMA 编码同窗可见上下文。

\[
p_{it}=\sum_{s\in\{1,2,4,8,16,32\}}
 [w_s a_{i,t-s}x_{i,t-s}+u_s a_{i,t-s}],\quad
e_{iq}=\operatorname{MMA}(a_i x_i)_q,\qquad
z_{it}=a_{it}(x_{it}-p_{it}).
\]

十二个参数在通道间共享。只有 \(p\) 受严格过去限制。MMA 可以读取同一窗口中该通道已到达的其他可见位置。\(z\) 扣除了共享线性预测分量，不能保证剔除所有自身可预测性。独立 Own 的重构是 \(p+\operatorname{head}(e)\)。

## 跨变量条件读取

对于接收通道 \(i\)，按物理采样轴取非自身发送端 \(j\) 的片段 \(z_j[16q-\ell:16q+16-\ell]\)，\(q\) 从零开始，\(\ell\in\{0,1,2,4,8,16,32\}\)。片段越界或全隐藏的候选无效。只在前 160 点的共同可见位置比较 \(z_{it}\) 与 \(z_{j,t-\ell}\)。在样本数 \(n\ge16\) 且双方中心平方和都大于 \(10^{-6}\) 时，计算截到 ±0.99999 的相关 \(\rho\) 和有截距的回归斜率 \(\beta\)。偏置为

\[
b_{ij\ell}=g^\top\left[
\operatorname{clip}(\sqrt{n-3}\operatorname{atanh}|\rho|-4,0,12),
\rho,n/80,\tanh\beta,\rho^2\right].
\]

无有效统计量时偏置为零。统计输入停止梯度，五维权重 \(g\) 可学习，初始为 \((1,0,0,0,0)\)。用可见残差构造片段的路径仍可反传。偏置只进入注意力，回归输出不直接插入预测。

在同一片和同一视图内采用共同坐标。\(\alpha_q=0\) 对应 Time，\(\alpha_q=\operatorname{sigmoid}(\operatorname{MLP}(\operatorname{mean}_i e_{iq}))\) 对应 FrFT。用既有离散分数阶基 \(V\) 及模态索引 \(k\) 定义

\[
T_{\alpha_q}=V\operatorname{diag}(\exp(-\mathrm{i}\pi\alpha_q k/2))V^\top .
\]

每个片段的 16 个结果按原序分为四组。Time 仍采用相同基底的零阶实现和分组。每组的四个系数实部、虚部与 16 位可见性、\(\ell/32\) 和同片发送编码拼成 token。共享线性投影形成键和值。查询由接收编码形成，键和查询各自加相同的组嵌入。对合法候选集合 \(\mathcal L\) 计算

\[
d_{iqb}=\sum_{(j,\ell)\in\mathcal L}
\operatorname{softmax}_{j,\ell}\left(Q_{iqb}^\top K_{jq\ell b}/4+b_{ij\ell}\right)V^{\rm val}_{jq\ell b},
\quad r_{iq}=W_o\operatorname{concat}_b\left[\operatorname{softmax}_b(W_b e_{iq})\,d_{iqb}\right].
\]

上式中的值向量与变换基分属不同操作。空集合读取为零。读取增量与原编码合并后，以原编码为幅度参照进入同一个重构头。

\[
h=(e+r)\sqrt{\frac{\|e\|^2+10^{-4}}{\|e+r\|^2+10^{-4}}},\qquad
\hat X=p+\operatorname{head}(h).
\]

图中灰色块代表隐藏位置。绿色支路是 Time 和 FrFT 共用的跨变量操作，两个版本只改变阶次生成。Own 跳过整条绿色路径。所有通道对称计算，输入没有接收位置、目标标签或生成器配对表。

## 从学习到部署

每对互补视图只采纳被遮挡侧的预测，拼回全窗 \(\hat X_h\)。片段嵌入 \(\phi\) 与编码器共享。令 \(q_*\) 为末片，\(T\) 为窗末时点，\(c\) 为通道数。

\[
s_h(X)=\frac1c\sum_i\left[|x_{iT}-\hat x_{hiT}|+
 1-\cos(\phi(X_{i,q_*}),\phi(\hat X_{hi,q_*}))\right],
\qquad S(X)=\tfrac15\sum_{h=1}^5s_h(X).
\]

第一阶段的正常目标 \(N\) 是全窗重构 MSE、0.005 倍原生 patch 损失和两视图过去预测全位置 MSE 的平均项之和。真实源 TEP、HAI 等权。真实 SELECT 沿用前两项，合成 SELECT 用五遮挡组正常重构 MSE。第二阶段从选中的 Z 开始，重建优化器。

每源每步取两对同记录且足迹不重叠的正常窗。按[原有训练规则](../correspondence/METHOD.md)选通道。在对应位置生成独立高斯向量 \(\eta\)，交换差为零的位置置零，编辑幅值为 \(\eta\|\delta\|_2/\|\eta\|_2\)，其中 \(\delta\) 为同通道的完整交换差。每源原窗集 \(X_d\) 与代理集 \(Y_d\) 各四窗。训练第 \(t\) 步用同一个遮挡组 \(h=1+(t\bmod5)\) 计算

\[
R_d = \frac1{16}\sum_{x\in X_d,y\in Y_d}
 \operatorname{softplus}\left(1+(s_h(x)-s_h(y))/a_d\right),\quad
 L_G = \operatorname{mean}_d N_d+\lambda\operatorname{mean}_d R_d .
\]

\(a_d\) 是选中 Z 在该源前 128 个正常代理基底窗的五组部署分数样本标准差，下限 \(10^{-6}\)。\(\lambda\) 是前八个固定正常训练步的等源正常梯度范数与辅助梯度范数加 \(10^{-12}\) 之比的中位数。权重一次确定。部署不需要代理和排序对，仍用 \(S\)。各结构的标尺和权重数值允许不同。A2 只作独立诊断。
