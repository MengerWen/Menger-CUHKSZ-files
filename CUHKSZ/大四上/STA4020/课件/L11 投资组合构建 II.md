**投资组合构建 II：**

*STA4020 · 金融市场统计建模*  
**石川（Chuan Shi）** · 香港中文大学（深圳）数据科学学院 · 2026 年秋季

## 1. 课程路线图与本讲重点

### 1.1 本讲概览

- 在投资组合优化中，输入质量往往比优化器本身更能限制优化效果。
- 预期收益率尤其棘手：
  - 难以估计，
  - 很不稳定，
  - 而且只要略有变化，就可能使组合权重变得极端。
- 本讲研究应对这一问题最重要的实用方法之一：**Black–Litterman 模型。**
- 核心思路是从市场隐含的均衡收益率出发，再在贝叶斯框架下用投资者观点更新这些收益率。
- 因此，本讲旨在为均值－方差优化生成**依据更充分、也更稳健的输入**，而非取代均值－方差优化。

**第 11 讲在课程中的位置**

- 前几讲中，我们讨论了经典的投资组合问题：

  $$
  \text{预期收益率} + \text{风险} \longrightarrow \text{最优投资组合}。
  $$

- 随后我们看到了这一框架在实践中为何容易受到估计误差的影响：
  - 协方差矩阵难以估计，
  - 预期收益率更难估计，
  - 而优化可能会放大这些误差。
- 为应对这些问题，第 10 讲探讨了
  - 对输入要求较低的配置方法，
  - 风险预算，
  - 尾部风险预算，
  - 以及实际约束。
- 第 11 讲顺着这一思路往下问：**如果我们确实想把预期收益率纳入优化，怎样才能避免过度依赖原始估计值？** Black–Litterman 模型是对这个问题最清晰的回答之一。

**路线图**

| 章节 | 主要问题 |
| --- | --- |
| 为什么使用 Black–Litterman 模型？ | 当输入的预期收益率含有噪声或不稳定时，标准的均值－方差优化为何会变得如此脆弱？ |
| 市场隐含先验 | 如何利用市场均衡权重和协方差矩阵推导出隐含的预期超额收益率？ |
| 投资者观点 | 如何用 $\mathbf{P}$、$\mathbf{q}$ 和 $\mathbf{\Omega}$ 以结构化的方式表达相对观点和绝对观点？ |
| 贝叶斯更新 | 贝叶斯框架如何结合市场先验与投资者观点，得到后验预期收益率和后验不确定性？ |
| 五只股票示例 | 在使用 C、GOOG、MSFT、PG 和 TSLA 构建投资组合的具体例子中，Black–Litterman 模型如何运作？ |

## 2. 为什么使用 Black–Litterman 模型？

### 2.1 一个假设的投资组合构建问题

- 考虑 A 到 G 共七项风险资产。
- 假设这些资产的收益率协方差矩阵如下一页所示。
- 首先，假设投资者无法根据未来的风险溢价对这些资产进行可靠排序，因此将七项资产的预期超额收益率都设为 5%。
- 以此为输入，通过均值－方差优化求得一个最优投资组合。
- 接下来，假设收到一份新的研究报告：
  - 资产 D 的预期超额收益率上升至 6%，
  - 资产 C 的预期超额收益率下降至 4%，
  - 资产 F 的预期超额收益率下降至 4%，
  - 其余资产的预期超额收益率均保持在 5%。

|  | 资产 A | 资产 B | 资产 C | 资产 D | 资产 E | 资产 F | 资产 G |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 资产 A | 0.02560 | 0.01585 | 0.01897 | 0.02233 | 0.01475 | 0.01638 | 0.01469 |
| 资产 B |  | 0.04121 | 0.03343 | 0.03603 | 0.01322 | 0.02469 | 0.02957 |
| 资产 C |  |  | 0.06150 | 0.05787 | 0.01849 | 0.03884 | 0.03098 |
| 资产 D |  |  |  | 0.07344 | 0.02015 | 0.04211 | 0.03309 |
| 资产 E |  |  |  |  | 0.04410 | 0.01701 | 0.01202 |
| 资产 F |  |  |  |  |  | 0.04000 | 0.02439 |
| 资产 G |  |  |  |  |  |  | 0.03497 |

**预期收益率的小幅变化可能显著改变投资组合**

![均值－方差权重对预期超额收益率的敏感性](../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E6%8F%92%E5%9B%BE/L11/677ea0-009-1.png)

### 2.2 为什么这是一个统计建模问题

- 在这个例子中，有三项资产调整后的预期收益率与原值仅相差 1 个百分点。然而，优化后的投资组合可能发生显著变化。
- 原因在于，预期超额收益率无法直接观测，必须估计：

  $$
  \hat{\boldsymbol{\mu}}^e = \boldsymbol{\mu}^e + \boldsymbol{\eta},
  $$

  其中，$\boldsymbol{\eta}$ 表示估计误差。
- 根据均值－方差原理，最优持仓满足以下比例关系：

  $$
  \boldsymbol{w}^{\star} \propto \boldsymbol{\Sigma}^{-1}\hat{\boldsymbol{\mu}}^e.
  $$

  因此，优化器会同时对信号和噪声作出反应。

**Black–Litterman 模型的解决办法**

- 这个例子并不意味着应该放弃优化。
- 它说明，我们需要更谨慎地给预期收益率建模。
- Black–Litterman 模型通过以下步骤解决这一问题：
  1. 以市场隐含的均衡收益率为起点，
  2. 以结构化的方式纳入投资者观点，
  3. 并明确考虑这些观点的不确定性。
- 从这个意义上说，Black–Litterman 模型是一个贝叶斯统计框架，用于在优化之前构建收益率输入。

## 3. 市场隐含先验

### 3.1 以市场均衡为起点

- Black–Litterman 模型的出发点很简单。在纳入主观观点之前，应以市场均衡为预期收益率的基准。
- 在均衡资产定价中，市场组合处于核心地位。
- 根据资本资产定价模型（CAPM），每项资产的预期超额收益率取决于该资产收益率与市场组合收益率之间的协方差。
- 由此得到一个自然的基准收益率向量，与观测到的市值权重一致。

### 3.2 从 CAPM 推导均衡预期超额收益率

- 用 $\boldsymbol{w}_m$ 表示市场组合的权重向量。
- 根据 CAPM，资产 $i$ 的预期超额收益率满足

  $$
  \pi_i = \beta_i(\mathbb{E}[R_m] - R_f),
  $$

  其中

  $$
  \beta_i = \frac{\operatorname{Cov}(R_i,R_m)}{\operatorname{Var}(R_m)}.
  $$
- 由于市场收益率为

  $$
  R_m = \boldsymbol{w}_m^\top\boldsymbol{R},
  $$

  所以有

  $$
  \operatorname{Cov}(R_i,R_m) = \boldsymbol{e}_i^\top\boldsymbol{\Sigma}\boldsymbol{w}_m.
  $$

- 将各项资产满足的 CAPM 均衡关系写成向量形式，得到

  $$
  \boldsymbol{\pi} = \frac{\mathbb{E}[R_m] - R_f}{\operatorname{Var}(R_m)}\boldsymbol{\Sigma}\boldsymbol{w}_m.
  $$
- 将市场风险厌恶系数定义为

  $$
  d = \frac{\mathbb{E}[R_m] - R_f}{\operatorname{Var}(R_m)}.
  $$
- 于是，市场均衡隐含的超额收益率向量可写成

  $$
  \boldsymbol{\pi} = d\boldsymbol{\Sigma}\boldsymbol{w}_m.
  $$
- 这就是 Black–Litterman 模型使用的市场隐含先验均值。

**如何理解市场隐含先验**

- 公式

  $$
  \boldsymbol{\pi} = d\boldsymbol{\Sigma}\boldsymbol{w}_m
  $$

  并不直接根据历史平均值预测预期收益率。
- 它反推出一个预期超额收益率向量，使观测到的市场组合成为均衡配置。
- 这一步通常称为**逆向优化**。
- 在模型中，反推得到的基准收益率向量与以下三项一致。
  - 资产池
  - 协方差矩阵
  - 观测到的市值权重

### 3.3 预期收益率的先验分布

- Black–Litterman 模型并不把 $\boldsymbol{\pi}$ 视为已知常量。
- 模型给预期超额收益率向量设定的先验分布为

  $$
  \boldsymbol{\mu}^e \sim \mathcal{N}(\boldsymbol{\pi}, \tau\boldsymbol{\Sigma}).
  $$
- 其中各符号的含义如下。
  - $\boldsymbol{\pi}$ 是市场隐含先验均值。
  - $\tau\boldsymbol{\Sigma}$ 是先验协方差矩阵。
  - $\tau$ 控制先验分布在 $\boldsymbol{\pi}$ 附近的集中程度。
- 因此，模型以市场均衡为起点，同时也考虑到这一均衡基准存在不确定性。
- 标量 $\tau$ 决定均衡先验的不确定程度。
- $\tau$ 越小，模型对市场隐含收益率向量 $\boldsymbol{\pi}$ 的信任程度就越高。
- $\tau$ 越大，先验分布就越分散，投资者观点对后验分布的影响也就越大。
- 实践中通常视具体情况选取 $\tau$。
- 从概念上讲，$\tau$ 的作用很简单，它控制模型在多大程度上让预期收益率贴近市场均衡水平。

## 4. 投资者观点

### 4.1 为什么投资者观点需要形式化表示

- 有了市场隐含先验之后，接下来的问题是：*投资者的看法应如何纳入模型？*
- 一种简单的做法是直接修改预期收益率向量中的部分分量。
- 但这样做会带来几个问题：
  - 观点往往只涉及部分预期收益率，
  - 许多观点是相对观点，而非绝对观点，
  - 不同观点的置信程度也可能不同。
- Black–Litterman 模型用结构化的统计形式表达观点，从而解决这些问题。
- 在实践中，投资者通常无法对所有资产都作出可靠的预测。
- 他们往往只有少数几项判断，例如：
  - 资产 A 的收益率应该在 5% 左右，
  - 资产 D 的表现应该优于资产 C，
  - 成长股应该跑赢防御股，
  - 某个地区的表现应该落后于另一个地区。
- 这些都是对预期收益率的**局部陈述**。
- Black–Litterman 模型正是为这种情形设计的：**观点少、信息不完整，而且明确表示不确定性。**

### 4.2 投资者观点的一般表达式

- 假设有 $N$ 项资产，并用
  $$
  \boldsymbol{\mu}^{e} \in \mathbb{R}^{N}
  $$
  表示预期超额收益率向量。
- 假设投资者有 $K$ 个观点。这些观点可以简洁地写成
  $$
  \mathbf{P}\boldsymbol{\mu}^{e} = \boldsymbol{q},
  $$
  其中：
  - $\mathbf{P}$ 是一个 $K \times N$ 矩阵，
  - $\boldsymbol{q}$ 是一个 $K \times 1$ 向量。
- 这是 Black–Litterman 模型中投资者观点的基本*确定性*表示（还没讲完！你马上就会明白我的意思！）。
- 表达式
  $$
  \mathbf{P}\boldsymbol{\mu}^{e} = \boldsymbol{q}
  $$
  应理解为一组关于预期收益率的线性关系。
- $\mathbf{P}$ 的每一行定义一个观点。
- $\boldsymbol{q}$ 中相应的分量给出这条观点对该线性组合的预期值。
- Black–Litterman 模型不要求投资者逐一指定 $\boldsymbol{\mu}^{e}$ 的各个分量。投资者只需指定自己持有观点的那些预期收益率组合。
- 矩阵 $\mathbf{P}$ 告诉我们**观点针对什么**。
- $\mathbf{P}$ 的每一行：
  - 选出一个观点涉及的资产，
  - 设定权重及其正负号，
  - 并定义一个特定的预期收益率线性组合。
- 从这个意义上说，$\mathbf{P}$ 将 $N$ 维资产空间映射到 $K$ 维观点空间。
- 通常 $K \ll N$，因此投资者只需指定少数几个观点。
- 向量 $\boldsymbol{q}$ 告诉我们**每个观点取什么值**。
- 它的维数为 $K$，因为每个观点都有一个目标值。
- $\boldsymbol{q}$ 的每个元素对应 $\mathbf{P}$ 的一行。
- 因此：
  - $\mathbf{P}$ 定义观点本身，
  - $\boldsymbol{q}$ 给出相应线性组合的预期值。
- 重要的是，$\boldsymbol{q}$ 属于观点空间，而非资产空间。
- 这种设定的一大优势是降维。
- 投资者只需指定 $K$ 个观点，无须直接估计 $N$ 维预期收益率向量。
- 这既减轻了认知负担，也减轻了统计负担。
- 没有明确观点的资产也会纳入考虑。它们仍以市场均衡先验为基准。

<span style="display:inline-block;border:1px solid">**模型把预测全部 $N$ 项预期收益率的问题简化为只表达 $K$ 个观点，并在其余部分自动采用市场均衡值。**</span>

- 表达式
  $$
  \mathbf{P}\boldsymbol{\mu}^{e} = \boldsymbol{q}
  $$
  已经涵盖了只有一个观点的情形。
- 如果只有一个观点，则 $K = 1$：
  - $\mathbf{P}$ 就是一个 $1 \times N$ 矩阵，
  - $\boldsymbol{q}$ 就是一个 $1 \times 1$ 向量。
- 因此，即使只有一个观点，仍然用同样的矩阵记法表示。
- 这种统一的处理方式既便于数学处理，也便于计算。

### 4.3 相对观点

- 相对观点比较两项资产或两个组合的预期超额收益率。
- 例如：
  $$
  \mu_A^{e} - \mu_B^{e} = 2\%.
  $$
- 这可以写成
  $$
  \mathbf{P} = \begin{bmatrix} 1 & -1 & 0 & \cdots & 0 \end{bmatrix}, \qquad \boldsymbol{q} = \begin{bmatrix} 0.02 \end{bmatrix}.
  $$
- 相对观点尤其自然，因为相比判断具体的收益率水平，投资者往往更有把握判断*谁的表现会优于谁*。

### 4.4 绝对观点

- Black–Litterman 模型常用于相对观点，也能纳入**绝对**观点。
- 例如：
  $$
  \mu_C^{e} = 5\%.
  $$
- 这可以写成
  $$
  \mathbf{P} = \begin{bmatrix} 0 & 0 & 1 & 0 & \cdots & 0 \end{bmatrix}, \qquad \boldsymbol{q} = \begin{bmatrix} 0.05 \end{bmatrix}.
  $$
- 因此，绝对观点只是同一种矩阵表示的另一个特例。

<span style="display:inline-block;border:1px solid">**同一框架可以用统一的方式纳入相对观点和绝对观点。**</span>

### 4.5 多个观点的矩阵形式

- 假设投资者有两条观点：
  1. 资产 A 的收益率比资产 B 高 2 个百分点。
  2. 资产 C 的预期超额收益率为 5%。
- 那么，这些观点可以写成
  $$
  \mathbf{P} = \begin{bmatrix} 1 & -1 & 0 & 0 & \cdots & 0 \\ 0 & 0 & 1 & 0 & \cdots & 0 \end{bmatrix}, \qquad \boldsymbol{q} = \begin{bmatrix} 0.02 \\ 0.05 \end{bmatrix}.
  $$
- 第一行表示一个相对观点，第二行表示一个绝对观点。

**投资者观点通常具有不确定性**

- 到目前为止，我们一直假定观点严格成立，并将其写成
  $$
  \mathbf{P}\boldsymbol{\mu}^{e}=\boldsymbol{q}.
  $$
- 但在实践中，投资者很少能完全确定自己的观点。
- 因此，Black–Litterman 模型在确定性表示的基础上加入误差项，将其写成
  $$
  \mathbf{P}\boldsymbol{\mu}^{e}=\boldsymbol{q}+e,
  $$
  其中 $e$ 表示**观点的不确定性**。
- 这意味着，模型将观点视为有信息价值的信号，而非完全准确的事实。
- 将不确定性项建模为
  $$
  e\sim\mathcal{N}(\mathbf{0},\boldsymbol{\Omega}),
  $$
  其中 $\boldsymbol{\Omega}$ 是观点误差的协方差矩阵。
- 因此，
  $$
  \mathbf{P}\boldsymbol{\mu}^{e}\sim\mathcal{N}(\boldsymbol{q},\boldsymbol{\Omega}).
  $$
- 在许多应用中，将 $\boldsymbol{\Omega}$ 设为对角矩阵。
- 这意味着，模型假定不同观点的误差相互独立，同时允许不同观点的置信程度不同。

### 4.6 $\Omega$ 有什么作用？

- 矩阵 $\boldsymbol{\Omega}$ 量化了投资者对每条观点的置信程度。
- 对角元素越小，对应观点的不确定性越低，投资者对它就越有把握。
- 对角元素越大，投资者对相应观点的把握就越小。
- 这样，Black–Litterman 模型就能区分以下两种情况。
  - 投资者深信的判断；
  - 投资者暂时持有的看法。

<span style="border:1px solid;display:inline-block;padding:0.2em 0.5em">**各条观点对模型的影响可以不同，$\Omega$ 决定每条观点应有多大的影响。**</span>

## 5. 贝叶斯更新

### 5.1 Black–Litterman 模型中的贝叶斯更新

- 现在，我们有两类信息可用来估计预期超额收益率。
  - 市场均衡先验。
  - 一组投资者观点。
- Black–Litterman 模型的核心任务是在同一统计框架下整合这两类信息。
- 模型用贝叶斯更新完成这一步。
- 得到的预期超额收益率的后验分布同时反映以下两方面。
  - 来自市场均衡的先验基准。
  - 按各自不确定性加权的投资者观点。

**先验与观点**

- 先验分布为
  $$
  \boldsymbol{\mu}^{e} \sim \mathcal{N}(\boldsymbol{\pi},\tau\boldsymbol{\Sigma}).
  $$
- 投资者观点表示为
  $$
  \mathbf{P}\boldsymbol{\mu}^{e}=\boldsymbol{q}+e,\qquad e\sim\mathcal{N}(0,\boldsymbol{\Omega}).
  $$
- 等价地，给定 $\boldsymbol{\mu}^{e}$，观点向量满足
  $$
  \boldsymbol{q}\mid\boldsymbol{\mu}^{e}\sim\mathcal{N}(\mathbf{P}\boldsymbol{\mu}^{e},\boldsymbol{\Omega}).
  $$
- 贝叶斯更新将这两个正态分布结合起来，得到 $\boldsymbol{\mu}^{e}$ 的后验分布。

### 5.2 似然函数

- 从观点方程出发
  $$
  \mathbf{P}\boldsymbol{\mu}^{e}=\boldsymbol{q}+e.
  $$
- 移项得到
  $$
  e=\mathbf{P}\boldsymbol{\mu}^{e}-\boldsymbol{q}.
  $$
- 由于
  $$
  e\sim\mathcal{N}(0,\boldsymbol{\Omega}),
  $$
  给定 $\boldsymbol{\mu}^{e}$ 时观测到 $\boldsymbol{q}$ 的似然为
  $$
  p(\boldsymbol{q}\mid\boldsymbol{\mu}^{e})\propto\exp\left(-\frac{1}{2}(\mathbf{P}\boldsymbol{\mu}^{e}-\boldsymbol{q})^{\top}\boldsymbol{\Omega}^{-1}(\mathbf{P}\boldsymbol{\mu}^{e}-\boldsymbol{q})\right).
  $$

- 若某个 $\boldsymbol{\mu}^{e}$ 使 $\mathbf{P}\boldsymbol{\mu}^{e}$ 接近所陈述的观点 $\boldsymbol{q}$，这个取值的似然就较高。
- 两者相差多远，用观点的精度矩阵 $\boldsymbol{\Omega}^{-1}$ 来度量。
- 因此，不确定性较小的观点对后验分布的影响更大。
- 用贝叶斯术语来说，似然告诉我们哪些 $\boldsymbol{\mu}^{e}$ 的取值与投资者陈述的观点最相符。

<span style="display:inline-block;border:1px solid;padding:0.2em 0.5em">**$\boldsymbol{\Omega}$ 越小，对观点的信心就越强，因此后验分布也更趋近于 $\boldsymbol{q}$。**</span>

### 5.3 预期超额收益率的后验分布

- 将先验与似然结合，得到多元正态后验分布
  $$
  \boldsymbol{\mu}^{e}\mid\boldsymbol{q}\sim\mathcal{N}(\boldsymbol{\mu}^{e}_{\mathrm{BL}},\mathbf{M}),
  $$
  其中
  $$
  \boldsymbol{\mu}^{e}_{\mathrm{BL}}=\left((\tau\boldsymbol{\Sigma})^{-1}+\mathbf{P}^{\top}\boldsymbol{\Omega}^{-1}\mathbf{P}\right)^{-1}\left((\tau\boldsymbol{\Sigma})^{-1}\boldsymbol{\pi}+\mathbf{P}^{\top}\boldsymbol{\Omega}^{-1}\boldsymbol{q}\right),
  $$
  且
  $$
  \mathbf{M}=\left((\tau\boldsymbol{\Sigma})^{-1}+\mathbf{P}^{\top}\boldsymbol{\Omega}^{-1}\mathbf{P}\right)^{-1}.
  $$

**我们来推导一下。**

**为什么后验分布仍然是正态分布？**

- $\boldsymbol{\mu}^{e}$ 的先验分布是多元正态分布。
- 观点误差也被建模为多元正态分布。
- 由于观点方程关于 $\boldsymbol{\mu}^{e}$ 是线性的，似然也是高斯形式。
- 正态先验与高斯似然结合，得到正态后验分布。
- 正是这种共轭性使 Black–Litterman 更新可以解析求解。

### 5.4 后验均值的直观理解

- 后验均值为
  $$
  \boldsymbol{\mu}^{e}_{\mathrm{BL}}=\left((\tau\boldsymbol{\Sigma})^{-1}+\mathbf{P}^{\top}\boldsymbol{\Omega}^{-1}\mathbf{P}\right)^{-1}\left((\tau\boldsymbol{\Sigma})^{-1}\boldsymbol{\pi}+\mathbf{P}^{\top}\boldsymbol{\Omega}^{-1}\boldsymbol{q}\right).
  $$
- 可以将它理解为以下两类信息**按精度加权的组合**。
  - 先验信息。
  - 来自投资者观点的信息。
- 因此，Black–Litterman 模型并不直接用观点取代先验。
- 模型按两者的相对精度分配权重。
- **先验贡献**
  $$
  (\tau\boldsymbol{\Sigma})^{-1}\boldsymbol{\pi}
  $$
  - 按精度加权的均衡先验。
  - $\tau$ 较小时，先验的影响更大。
- **观点贡献**
  $$
  \mathbf{P}^{\top}\boldsymbol{\Omega}^{-1}\boldsymbol{q}
  $$
  - 按精度加权的观点。
  - $\boldsymbol{\Omega}$ 较小时，观点的影响更大。
- 将两项贡献相加，再乘以总精度矩阵的逆，就得到后验均值。

### 5.5 理解 $(\tau\boldsymbol{\Sigma})^{-1}$ 和 $(\tau\boldsymbol{\Sigma})^{-1}\boldsymbol{\pi}$

- $(\tau\boldsymbol{\Sigma})^{-1}$
  - 表示先验的精度，即协方差矩阵的逆。
  - $\tau$ 越小，对先验的信心越强。
- $(\tau\boldsymbol{\Sigma})^{-1}\boldsymbol{\pi}$
  - 按精度加权的 $\boldsymbol{\mu}^{e}$ 的先验。
  - 用先验精度为这部分信息加权，体现其不确定性。

<span style="display:inline-block;border:1px solid;padding:0.2em 0.5em">**$(\tau\boldsymbol{\Sigma})^{-1}\boldsymbol{\pi}$ 决定先验（市场均衡）对 $\boldsymbol{\mu}^{e}$ 的后验均值有多大影响。**</span>

**理解 $\mathbf{P}^{\top}\boldsymbol{\Omega}^{-1}\boldsymbol{q}$ 的各个组成部分**

- **各组成部分**
  - $K\times N$ 矩阵 $\mathbf{P}$ 给出各项资产在每条观点中的权重，将观点与资产联系起来。
  - $K\times K$ 矩阵 $\boldsymbol{\Omega}$ 是观点误差的协方差矩阵。
  - $K\times K$ 矩阵 $\boldsymbol{\Omega}^{-1}$ 表示观点的精度，即协方差矩阵的逆。
  - $K\times 1$ 向量 $\boldsymbol{q}$ 给出各观点的预期超额收益率。
- **示例**
  $$
  \mathbf{P}=\begin{bmatrix}1&0&-1&0\\1&-0.5&0&-0.5\end{bmatrix},\qquad
  \boldsymbol{\Omega}^{-1}=\begin{bmatrix}25&0\\0&100\end{bmatrix},\qquad
  \boldsymbol{q}=\begin{bmatrix}0.02\\0.03\end{bmatrix}
  $$

### 5.6 理解 $\mathbf{P}^{\top}\Omega^{-1}q$

- **计算 $\Omega^{-1}q$：**

  $$
  \Omega^{-1}q = \begin{bmatrix}25 & 0 \\ 0 & 100\end{bmatrix} \times \begin{bmatrix}0.02 \\ 0.03\end{bmatrix} = \begin{bmatrix}0.5 \\ 3.0\end{bmatrix}
  $$

- **观察：**
  - $\Omega^{-1}$ 用各条观点的精度对相应的预期值（$q$）进行缩放。
  - 精度越高（不确定性越低）的观点，获得的权重越大。

**<span style="display:inline-block;border:1px solid;padding:0.2em 0.5em">$\Omega^{-1}q$ 是按精度加权的观点向量，突出了更有把握的观点。</span>**

- **计算 $\mathbf{P}^{\top}(\Omega^{-1}q)$：**

  $$
  \mathbf{P}^{\top}(\Omega^{-1}q) = \begin{bmatrix}1 & 1 \\ 0 & -0.5 \\ -1 & 0 \\ 0 & -0.5\end{bmatrix} \times \begin{bmatrix}0.5 \\ 3.0\end{bmatrix} = \begin{bmatrix}3.5 \\ -1.5 \\ -0.5 \\ -1.5\end{bmatrix}
  $$

- **观察：**
  - $\mathbf{P}^{\top}(\Omega^{-1}q)$ 将按精度加权的观点映射回资产空间。
  - 结果反映了观点如何影响资产的预期超额收益率。
  - 正值和负值体现了观点对资产的影响方向。

**<span style="display:inline-block;border:1px solid;padding:0.2em 0.5em">$\mathbf{P}^{\top}\Omega^{-1}q$ 量化了根据观点对资产预期超额收益率所作的精度加权调整。</span>**

### 5.7 理解 $\mathbf{P}^{\top}\Omega^{-1}\mathbf{P}$

- **涉及的矩阵：**
  - $K \times N$ 矩阵 $\mathbf{P}$ 将观点与资产联系起来（给出各项资产在每条观点中的权重）。
  - $K \times K$ 矩阵 $\Omega$ 是观点误差的协方差矩阵。
  - $K \times K$ 矩阵 $\Omega^{-1}$ 是观点的精度矩阵（协方差矩阵的逆）。
- **示例：**

  $$
  \mathbf{P} = \begin{bmatrix}1 & 0 & -1 & 0 \\ 1 & -0.5 & 0 & -0.5\end{bmatrix},\qquad \Omega = \begin{bmatrix}0.2^{2} & 0 \\ 0 & 0.1^{2}\end{bmatrix},\qquad \Omega^{-1} = \begin{bmatrix}25 & 0 \\ 0 & 100\end{bmatrix}
  $$

- **计算 $\Omega^{-1}\mathbf{P}$**

  $$
  \Omega^{-1}\mathbf{P} = \begin{bmatrix}25 & 0 \\ 0 & 100\end{bmatrix} \times \begin{bmatrix}1 & 0 & -1 & 0 \\ 1 & -0.5 & 0 & -0.5\end{bmatrix} = \begin{bmatrix}25 & 0 & -25 & 0 \\ 100 & -50 & 0 & -50\end{bmatrix}
  $$

- **观察：**
  - 负值源于 $\mathbf{P}$ 中的负权重。
  - 这些负值反映了某些观点对相应资产「相对不看好」。
  - **这里看绝对值即可。**

**<span style="display:inline-block;border:1px solid;padding:0.2em 0.5em">$\Omega^{-1}\mathbf{P}$ 将观点的精度分配到各项资产。</span>**

- **计算 $\mathbf{P}^{\top}(\Omega^{-1}\mathbf{P})$**

  $$
  \mathbf{P}^{\top}(\Omega^{-1}\mathbf{P}) = \begin{bmatrix}1 & 1 \\ 0 & -0.5 \\ -1 & 0 \\ 0 & -0.5\end{bmatrix} \times \begin{bmatrix}25 & 0 & -25 & 0 \\ 100 & -50 & 0 & -50\end{bmatrix} = \begin{bmatrix}125 & -50 & -25 & -50 \\ -50 & 25 & 0 & 25 \\ -25 & 0 & 25 & 0 \\ -50 & 25 & 0 & 25\end{bmatrix}
  $$

- **观察：**
  - 对角线元素表示汇总后的精度，体现了综合所有观点后对每项资产的最终信心水平。
  - 非对角线元素反映观点在资产之间引入的关联，由观点中的资产权重和观点精度共同决定。

**<span style="display:inline-block;border:1px solid;padding:0.2em 0.5em">$\mathbf{P}^{\top}\Omega^{-1}\mathbf{P}$ 根据观点量化每项资产的精度。</span>**

### 5.8 后验分布的精度与不确定性

- **合并精度**
  $$
  (\tau\boldsymbol{\Sigma})^{-1}+\mathbf{P}^{\top}\boldsymbol{\Omega}^{-1}\mathbf{P}
  $$
  把先验精度与映射到资产空间的观点精度相加。
- **求逆**
  $$
  \left((\tau\boldsymbol{\Sigma})^{-1}+\mathbf{P}^{\top}\boldsymbol{\Omega}^{-1}\mathbf{P}\right)^{-1}
  $$
  对合并后的精度矩阵求逆，得到衡量后验不确定性的协方差矩阵。

<span style="border:1px solid">**合并后精度矩阵的逆反映了后验不确定性。**</span>

### 5.9 按精度加权合并先验与观点

- **合并按精度加权的预期超额收益率**
  $$
  (\tau\boldsymbol{\Sigma})^{-1}\boldsymbol{\pi}+\mathbf{P}^{\top}\boldsymbol{\Omega}^{-1}\boldsymbol{q}
  $$
  这一项由两部分相加得到。
  - 按精度加权的先验预期超额收益率 $(\tau\boldsymbol{\Sigma})^{-1}\boldsymbol{\pi}$。
  - 按精度加权的观点贡献 $\mathbf{P}^{\top}\boldsymbol{\Omega}^{-1}\boldsymbol{q}$。
- 这一结果综合了先验与观点，反映各项资产的整体预期超额收益率。

<span style="border:1px solid">**这一项汇总了先验与观点中按精度加权的信息。**</span>

### 5.10 后验分布的完整形式

- $\mu^e$ 的后验均值
  $$
  \left((\tau\boldsymbol{\Sigma})^{-1}+\mathbf{P}^{\top}\boldsymbol{\Omega}^{-1}\mathbf{P}\right)^{-1}
  \left((\tau\boldsymbol{\Sigma})^{-1}\boldsymbol{\pi}+\mathbf{P}^{\top}\boldsymbol{\Omega}^{-1}\boldsymbol{q}\right)
  $$
- $\mu^e$ 的后验协方差矩阵
  $$
  \left((\tau\boldsymbol{\Sigma})^{-1}+\mathbf{P}^{\top}\boldsymbol{\Omega}^{-1}\mathbf{P}\right)^{-1}
  $$
- $\mu^e$ 的后验分布
  $$
  \mathcal{N}\left(\mu^e_{\text{posterior}},\left((\tau\boldsymbol{\Sigma})^{-1}+\mathbf{P}^{\top}\boldsymbol{\Omega}^{-1}\mathbf{P}\right)^{-1}\right)
  $$

<span style="border:1px solid">**后验分布综合了先验信息和投资者观点，并考虑了两者的不确定性。**</span>

**再补充一点**

- $\left((\tau\boldsymbol{\Sigma})^{-1}+\mathbf{P}^{\top}\boldsymbol{\Omega}^{-1}\mathbf{P}\right)^{-1}$ 是后验**预期**超额收益率的协方差矩阵。进行资产配置时，我们还需要知道**收益率**的后验协方差矩阵。
- 资产收益率的后验协方差矩阵为
  $$
  \boldsymbol{\Sigma}_{\mathrm{BL}}=\boldsymbol{\Sigma}+\left((\tau\boldsymbol{\Sigma})^{-1}+\mathbf{P}^{\top}\boldsymbol{\Omega}^{-1}\mathbf{P}\right)^{-1},
  $$
  - $\boldsymbol{\Sigma}$ 刻画收益率围绕均值的波动。
  - $\left((\tau\boldsymbol{\Sigma})^{-1}+\mathbf{P}^{\top}\boldsymbol{\Omega}^{-1}\mathbf{P}\right)^{-1}$ 表示均值本身的不确定性。
- 在实践中，可以直接用样本数据估计，也可以用收缩方法估计 $\boldsymbol{\Sigma}$。

**为什么后验协方差会多出一项？**

- 在标准的均值－方差优化中，我们只有
  $$
  \boldsymbol{\Sigma}\quad\text{（收益率围绕均值波动的不确定性）。}
  $$
- 但均值本身也有**不确定性**，投资者给出主观观点时尤其如此。
- Black–Litterman 后验协方差明确区分了这两种不确定性的来源。
  $$
  \underbrace{\boldsymbol{\Sigma}}_{\text{收益率的不确定性}}+\underbrace{\left((\tau\boldsymbol{\Sigma})^{-1}+\mathbf{P}^{\top}\boldsymbol{\Omega}^{-1}\mathbf{P}\right)^{-1}}_{\text{均值的不确定性}}.
  $$
- 这个额外项对不确定性较高的观点施加惩罚，防止优化器给预期收益率难以准确估计的资产过高的权重。
- 换言之，它并不改进对 $\boldsymbol{\Sigma}$ 本身的估计，而是提高所得组合权重的**稳健性**。

### 5.11 在资产配置中使用后验参数

- 有了后验均值 $\mu^e_{\mathrm{BL}}$ 和后验协方差矩阵 $\boldsymbol{\Sigma}_{\mathrm{BL}}$，我们就可以应用标准的均值－方差优化框架，求出最优组合权重。
- **重要提示：** Black–Litterman 框架具有灵活性。
  - 先验不一定要基于市场均衡收益率。
  - 可以使用其他先验，例如长期样本均值。

<span style="border:1px solid">**Black–Litterman 框架的灵活性允许针对不同情景定制先验。**</span>

### 5.12 一个假设示例：从先验到单一观点

- 现在回到包含七项资产的假设示例。
- 利用市场组合权重 $\boldsymbol{w}_m$、协方差矩阵 $\boldsymbol{\Sigma}$ 及市场风险厌恶系数 $d=2.5$，我们计算市场隐含先验
  $$
  \boldsymbol{\pi}=d\boldsymbol{\Sigma}\boldsymbol{w}_m.
  $$
- 得到的市场权重和隐含超额收益率如下表所示。

  |  | A | B | C | D | E | F | G |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | $w_m$ | 1.6% | 2.2% | 5.2% | 5.5% | 11.6% | 12.4% | 61.5% |
  | $\pi$ | 3.94% | 6.92% | 8.36% | 9.03% | 4.30% | 6.77% | 7.56% |

- 现在考虑一个主动观点。
  $$
  \mu_D^e-\frac{1}{2}\mu_C^e-\frac{1}{2}\mu_F^e=0.05.
  $$

**单一观点的编码及其对投资组合的影响**

- 考虑资产顺序 $[A,B,C,D,E,F,G]$。
- 该观点编码为
  $$
  \begin{aligned}
  \mathbf{P}&=\begin{bmatrix}0&0&-0.5&1&0&-0.5&0\end{bmatrix},\\
  \boldsymbol{q}&=\begin{bmatrix}0.05\end{bmatrix},\qquad \boldsymbol{\Omega}=\begin{bmatrix}0.2^2\end{bmatrix}.
  \end{aligned}
  $$
- 相比资产 C 和 F，这一观点更看好资产 D。
- 先求出无约束下各风险资产的权重，再归一化，使权重之和为 1。

![市场均衡权重与 Black–Litterman 权重与单一观点下的主动权重](../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E6%8F%92%E5%9B%BE/L11/677ea0-069-1.png)

**单一观点带来局部且易于解释的权重偏移**

- Black–Litterman 投资组合与给定观点高度一致。
- 相对于市场均衡：
  - 资产 D 的权重从 5.50% 上升至 8.88%，
  - 资产 C 的权重从 5.20% 下降至 3.51%，
  - 资产 F 的权重从 12.40% 下降至 10.71%。
- 更重要的是，这条观点没有直接涉及资产 A、B、E 和 G，因此它们的权重仍保持在市场均衡水平。
- 这与朴素的均值－方差优化形成鲜明对比。在朴素的均值－方差优化中，只改动少数资产的预期收益率，就可能让整个组合的权重大幅调整，且难以解释。

### 5.13 两个观点：合并多项相对基准的权重调整

- 现在加入第二个观点：
  $$
  \mu_B^e - \mu_G^e = 0.03.
  $$
- 于是
  $$
  \mathbf{P} = \begin{bmatrix}
  0 & 0 & -0.5 & 1 & 0 & -0.5 & 0 \\
  0 & 1 & 0 & 0 & 0 & 0 & -1
  \end{bmatrix},
  $$
  $$
  \boldsymbol{q} = \begin{bmatrix}
  0.05 \\
  0.03
  \end{bmatrix},
  \qquad
  \boldsymbol{\Omega} = \begin{bmatrix}
  0.2^2 & 0 \\
  0 & 0.2^2
  \end{bmatrix}.
  $$
- 新的投资组合提高了 B 的权重、降低了 G 的权重，同时保留了先前对 D 的增配和对 C、F 的减配。

![市场均衡与 Black–Litterman 权重与两个观点下的主动权重](../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E6%8F%92%E5%9B%BE/L11/677ea0-072-1.png)

## 6. 五只股票的示例

### 6.1 市场权重与隐含先验收益率

- 我们用样本期末这五只股票的市值权重作为 $\boldsymbol{w}_m$：

  | | C | GOOG | MSFT | PG | TSLA |
  |---|---:|---:|---:|---:|---:|
  | $w_m$ | 4.10% | 29.67% | 47.61% | 8.42% | 10.19% |

- 取 $d=3$，市场隐含的每周超额收益率向量为

  $$
  \boldsymbol{\pi}=\begin{bmatrix}0.001613\\0.004006\\0.003672\\0.001212\\0.006315\end{bmatrix},
  $$

  其中，资产依次为 C、GOOG、MSFT、PG 和 TSLA。

- 这些隐含均衡收益率同时反映了：
  - 市值权重，
  - 以及资产的协方差结构。
- 例如，TSLA 的隐含收益率相对较高，部分原因是它的方差和协方差较大。
- GOOG 和 MSFT 的隐含收益率也相对较高，因为它们在市值加权组合中占比较大。
- 因此，先验收益率的排序并非仅由市场权重决定。

**这里的“市场”究竟指什么？**

- 有一点容易忽略，却很重要：隐含均衡收益率向量 $\boldsymbol{\pi}$ 完全取决于用来界定市场的资产池。
- 在本讲的示例中，$\boldsymbol{\pi}$ 只用这五只股票推导得出。
- 因此，应将它理解为**这五只股票范围内**的均衡先验，而非普遍适用的市场均衡收益率向量。
- 如果改用标普 500 指数成分股或全球股票作为资产池，$\boldsymbol{\Sigma}$ 和 $\boldsymbol{w}_m$ 都会改变，$\boldsymbol{\pi}$ 也会随之改变。

### 6.2 Black–Litterman 是一个框架

- 从数学上看，贝叶斯更新并不要求先验均值采用市场隐含均衡收益率。
- 更一般地，后验均值可写为

  $$
  \boldsymbol{\mu}_{\mathrm{BL}}=\left[(\tau\boldsymbol{\Sigma})^{-1}+\mathbf{P}^{\top}\boldsymbol{\Omega}^{-1}\mathbf{P}\right]^{-1}\left[(\tau\boldsymbol{\Sigma})^{-1}\boldsymbol{\pi}_{\mathrm{prior}}+\mathbf{P}^{\top}\boldsymbol{\Omega}^{-1}\boldsymbol{q}\right].
  $$

- 原则上，$\boldsymbol{\pi}_{\mathrm{prior}}$ 可以来自：
  - 长期历史均值，
  - 分析师预测，
  - 因子模型，
  - 或其他预测系统。
- 尽管从数学上说可以采用其他先验，Black–Litterman 的实际应用价值通常在于**不**以原始历史平均收益率为起点。
- 历史均值估计的噪声极大，往往会产生不稳定的均值－方差组合。
- 市场隐含先验提供了一个更有约束、也更易于从经济角度解释的基准。
- 因此，如果用原始样本均值作为先验均值，公式仍然适用，但模型会更接近一般的贝叶斯收缩估计量，而非经典的 Black–Litterman 框架。

**投资者观点的经济依据**

- 2023 年 2 月的观点（当然存在后见之明偏差！仅供说明！）：
  1. **GOOG 与 MSFT 的比较：** 由于 ChatGPT Pro 上线，预计 GOOG 每周跑赢 MSFT 0.1%，不确定性为 1%。
  2. **TSLA：** 盈利和营收都超过分析师一致预期，但毛利率显著下降。每周预期超额收益率为 0.3%，不确定性为 1%。
  3. **PG：** 观点中性。每周预期超额收益率为 0%，不确定性为 1%。
  4. **C：** 净利润显著下降。每周预期超额收益率为 −0.05，不确定性为 0.5%。

$$
\mathbf{P}=\begin{bmatrix}1&0&0&0&0\\0&1&-1&0&0\\0&0&0&1&0\\0&0&0&0&1\end{bmatrix},\quad
\boldsymbol{q}=\begin{bmatrix}-0.0005\\0.001\\0.0\\0.003\end{bmatrix},\quad
\boldsymbol{\Omega}=\begin{bmatrix}0.005^2&0&0&0\\0&0.01^2&0&0\\0&0&0.01^2&0\\0&0&0&0.01^2\end{bmatrix}
$$

**$\Omega$ 必须是对角矩阵吗？**

- 不必。理论上，观点误差的协方差矩阵 $\boldsymbol{\Omega}$ 不必是对角矩阵。
- 采用对角矩阵，就意味着假设不同观点的误差相互独立。
- 这样处理通常便于教学和实现，但贝叶斯框架并无这一要求。
- 如果两条观点源于同一因素，例如同一次宏观冲击或对整个行业的同一个判断，它们的误差就可能相关。
- 在这种情况下，$\boldsymbol{\Omega}$ 的非对角元素取非零值可能更符合实际。

### 6.3 先验与后验预期超额收益率

![先验与后验预期超额收益率](../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E6%8F%92%E5%9B%BE/L11/677ea0-081-1.png)

**Black–Litterman 与基准组合的权重比较**

![投资组合权重](../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E6%8F%92%E5%9B%BE/L11/677ea0-082-1.png)

- 基于历史数据的均值－方差组合给 C 和 TSLA 较高的权重，因为它直接用样本内平均收益率作为优化输入。
- 相比之下，Black–Litterman 组合在 C 和 PG 上的权重为零，仓位主要集中在 GOOG 和 MSFT。
- 这同时反映了：
  - 投资者的观点，
  - 以及约束优化中使用的协方差结构。
- 具体而言，Black–Litterman 并非简单地买入后验预期收益率最高的资产。它求解的仍是一个权衡风险和收益的问题。

### 6.4 样本外累计财富

![样本外累计财富](../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E6%8F%92%E5%9B%BE/L11/677ea0-084-1.png)

**样本外表现汇总**

| 投资组合 | 年化收益率 | 年化波动率 | 夏普比率 | 最大回撤 |
| --- | --- | --- | --- | --- |
| 等权重组合 | 32.26% | 19.10% | 1.68 | −8.38% |
| 基于历史数据的均值－方差优化组合 | 15.54% | 21.89% | 0.71 | −10.23% |
| Black–Litterman 组合 | 62.60% | 24.67% | 2.53 | −5.28% |

- 在这个具体例子中，Black–Litterman 组合的样本外表现最好。
- 它的最大回撤也是三个组合中最小的。
- 这些观点是为教学设定的，用到了事后才知道的信息。
- 因此，本例的目的*并非*证明投资者在当时就能作出这些具体预测。
- 本例也无法证明 Black–Litterman 模型会自动带来更好的样本外表现。
- 本例旨在展示如何以系统且可解释的方式，将一组明确的观点转化为组合权重。

**Black–Litterman 模型究竟解决了什么问题？**

- Black–Litterman 模型并不解决*观点从何而来*的问题。
- 它解决的是*应当如何使用观点*的问题。
- 投资者仍需做研究、作判断，并遵守投资纪律，逐一明确以下事项。
  - 某个观点是绝对观点还是相对观点。
  - 该观点针对哪个期限的收益率。
  - 对该观点有多大的把握。
  - 不同观点的误差是否可能相关。
- Black–Litterman 模型只是提供了一个透明的框架，用于将这些判断转化为投资组合优化的输入。

## 7. 要点回顾与展望

### 7.1 第 11 讲的要点

- Black–Litterman 模型最深远的贡献并不只是给出一个后验均值公式。
- 它改变了我们设定资产配置问题的方式。
- 投资者无须给出一个含噪声的完整预期收益率向量，只需提供：
  - 一个按明确原则设定的先验，
  - 少量结构化观点，
  - 对这些观点的明确置信程度。
- 正因如此，Black–Litterman 模型在实践中仍然十分有用。它在同一个一致的框架中把理论、市场信息和投资者判断联系起来。

**Black–Litterman 模型在投资组合构建中的位置**

- 均值－方差优化告诉我们，在给定预期收益率和风险的情况下，如何构建最优投资组合。
- 风险平价和尾部风险方法降低了对预期收益率预测的依赖，并强调稳健性。
- Black–Litterman 模型采用折中做法：
  - 它保留了预期收益率，
  - 同时对原始样本均值持保留态度。
- 它从均衡基准出发，只允许投资者在有明确观点的地方偏离基准。

### 7.2 展望

- 本讲着重介绍了如何通过贝叶斯更新和结构化的投资者观点，改进投资组合构建的输入。
- 下一讲将从两个方向拓展投资组合构建：
  - **凯利准则：** 按长期增长目标选择投资组合。
  - **贝叶斯计算：** 在闭式解之外开展投资组合推断。
- 贯穿其中的主题仍然相同：

<span style="border:1px solid;display:inline-block">**要做出更好的投资组合决策，既需要更好的模型，也需要更好的方法来用这些模型进行计算。**</span>

<span style="display:inline-block;width:100%;text-align:center">*有问题吗？*</span>

*© 2024–2026 Chuan Shi · 香港中文大学（深圳）数据科学学院 · [英文课件](../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E5%8E%9F%E4%BB%B6/%E8%AF%BE%E4%BB%B6/STA4020_L11_Portfolio%20Construction%20II%281%29.pdf)*
