**投资组合构建 III：基于 MCMC 的贝叶斯计算**

*STA4020 · 金融市场统计建模*  
**石川（Chuan Shi）** · 香港中文大学（深圳）数据科学学院 · 2026 年秋季

## 1. 课程路线图与本讲重点

### 1.1 本讲概览

- 上一讲介绍了如何运用贝叶斯思维将先验信息与数据结合起来，尤其是在 Black–Litterman 框架中。
- 这自然引出了一个更深层的计算问题：
  - 当贝叶斯投资组合模型复杂到无法进行**闭式后验分析**时，会怎样？
- 本讲通过**贝叶斯计算**来回答这个问题，重点包括：
  - 蒙特卡洛方法；
  - 马尔可夫链；
  - 马尔可夫链蒙特卡洛（MCMC）；
  - 作为核心算法思想的 Metropolis–Hastings 方法。
- **投资组合构建不仅取决于模型，还取决于实际能否完成模型所需的计算。**
- 前几讲建立了经典投资组合框架：

  $$
  \text{预期收益率} + \text{风险} \longrightarrow \text{最优投资组合。}
  $$

- 随后，我们研究了应对这一框架脆弱性的实际方法：
  - 第 10 讲重点介绍了所需输入较少的构建方法和基于风险的构建方法；
  - 第 11 讲通过 Black–Litterman 框架展示了如何运用贝叶斯更新，让用作模型输入的预期收益率估计更有依据。
- 第 12 讲将讨论再推进一步：
  - 更换计算工具，从闭式贝叶斯推断转向基于模拟的推断。
- 这之所以重要，是因为更丰富的贝叶斯模型在概念上往往很有吸引力，但**它们的后验通常过于复杂，难以用解析方法分析。**

**路线图**

| 章节 | 主要问题 |
| --- | --- |
| 从闭式贝叶斯推断到贝叶斯计算 | 为什么 Black–Litterman 模型的后验有闭式解，而更一般的贝叶斯投资组合模型往往需要借助数值计算？ |
| 蒙特卡洛、马尔可夫链与 MCMC | 如何将随机抽样与马尔可夫链结合起来，从复杂后验中抽样？ |
| Metropolis–Hastings | 如何构造一条马尔可夫链，使其平稳分布恰好是我们关心的后验分布？ |
| MCMC 对投资组合构建的重要性 | MCMC 如何将贝叶斯投资组合分析扩展到共轭模型以外，并支持在不确定性下进行更丰富的决策？ |

## 2. 从闭式贝叶斯推断到贝叶斯计算

### 2.1 为什么贝叶斯计算对投资组合建模很重要

- 在前几讲中，我们用贝叶斯思想将先验信息与观测数据结合起来。
- 在简单情形下，可以通过解析推导得到后验分布。
- Black–Litterman 模型就是一个很好的例子。在高斯假设下，后验预期收益率有闭式表达式。
- 然而，在更贴近现实的金融模型中，后验往往过于复杂，难以写出其闭式表达式。
- 于是，问题就变成了一个计算问题：

<span style="display:inline-block;width:100%;text-align:center;border:1px solid">***当我们无法显式计算后验时，如何进行贝叶斯推断？***</span>

- 在 Black–Litterman 模型中，共轭性和高斯结构使后验易于处理。
- 但贝叶斯投资组合建模的许多扩展会失去这一便利：
  - 非线性似然
  - 层次先验
  - 潜在因子结构
  - 状态转换模型
  - 从大量候选预测变量中做变量选择。
- 在这些情形中，后验分布仍然存在，但用解析方法做积分、刻画分布特征，甚至求出归一化常数，都可能很困难。
- MCMC 通过从后验分布中抽样，让我们能够间接处理后验分布。

### 2.2 贝叶斯推断

- 在贝叶斯统计中，我们根据观测数据 $X$ 更新对参数 $\boldsymbol{\theta}$ 的信念。
- 这一更新过程由**贝叶斯定理**形式化表示：

  $$
  p(\boldsymbol{\theta}\mid X)=\frac{p(X\mid\boldsymbol{\theta})p(\boldsymbol{\theta})}{p(X)}.
  $$

- 其中：
  - $p(\boldsymbol{\theta})$ 是**先验**分布。
  - $p(X\mid\boldsymbol{\theta})$ 是**似然**。
  - $p(X)$ 是**边际似然**或**证据**。
  - $p(\boldsymbol{\theta}\mid X)$ 是**后验**分布。
- 贝叶斯推断的目标是刻画后验 $p(\boldsymbol{\theta}\mid X)$。
- 边际似然

  $$
  p(X)=\int p(X\mid\boldsymbol{\theta})p(\boldsymbol{\theta})\,d\boldsymbol{\theta},
  $$

  往往难以直接计算。
- 借助 MCMC，我们**无需**显式计算 $p(X)$ 就能近似后验。

  $$
  p(\boldsymbol{\theta}\mid X)\propto p(X\mid\boldsymbol{\theta})p(\boldsymbol{\theta}).
  $$

- 这一正比关系是许多 MCMC 算法的出发点。

**使用 MCMC 进行贝叶斯推断**

- 我们把参数 $\boldsymbol{\theta}$ 的取值视为随机过程的**状态**。
- 然后构造一条马尔可夫链 $\{\boldsymbol{\theta}^{(t)}\}_{t=0}^{\infty}$，其中每个新状态仅依赖于当前状态。
- 构造这条链的主要目标是让它的平稳分布等于后验分布 $p(\boldsymbol{\theta}\mid X)$。
- 一旦链的状态分布接近平稳分布，就可以用它生成的样本估计后验均值、方差、区间及其他感兴趣的量。

<span style="display:inline-block;border:1px solid">**当无法直接计算后验时，MCMC 使贝叶斯推断成为可能。**</span>

## 3. 蒙特卡洛、马尔可夫链与 MCMC

**马尔可夫链蒙特卡洛（MCMC）基础**

<span style="border:1px solid">**MCMC 是一种从复杂概率分布中抽取样本的计算方法，尤其适用于贝叶斯后验分布。**</span>

- 顾名思义，它有两个组成部分，即**蒙特卡洛**和**马尔可夫链**。
- 我们先用一个直观的例子说明它们各自的作用。

<span style="border:1px solid">设想你想估计一大片森林中所有树木的平均高度。逐棵测量并不现实。那该怎么办呢？</span>

### 3.1 蒙特卡洛

<span style="border:1px solid">问题是，你想估计一大片森林中所有树木的平均高度，但逐棵测量并不现实。</span>

- 随机选取一些树，测量它们的高度，再对测量值取平均。
- 这种利用**随机抽样**进行估计的过程称为蒙特卡洛。
- 这是一种通用的计算思路，利用随机性来近似难以精确计算的量。

<span style="border:1px solid">**然而，简单随机抽样可能无法准确反映整片森林的树高分布。**</span>

### 3.2 马尔可夫链

<span style="border:1px solid">还是这个问题，我们希望能系统地探索一个庞大而复杂的空间。</span>

- 马尔可夫链由一系列随机状态组成。给定当前状态，下一步的状态分布与此前的历史无关。
- 这称为**无记忆性**。
- 随着链的演进，其状态分布可能收敛到一个**平稳分布**，也就是说，长期来看，处于各个状态的概率会趋于稳定。

<span style="border:1px solid">**如果能设计一条以目标分布为平稳分布的马尔可夫链，就可以用这条链长期运行产生的样本进行推断。**</span>

### 3.3 结合蒙特卡洛与马尔可夫链

- 在 MCMC 中，我们用马尔可夫链来**探索所有可能取值构成的空间**。
- 我们将链设计成**在目标分布赋予较高概率的区域停留更久**。
- 将蒙特卡洛的随机抽样思路与沿马尔可夫链探索状态空间的做法结合起来，即使直接抽样很困难，我们也能近似复杂的目标分布。

<span style="border:1px solid">**在贝叶斯推断中，例子里的“森林”就是参数空间，目标分布就是后验分布。**</span>

**MCMC 小结**

- **蒙特卡洛：** 利用随机抽样进行估计。
- **马尔可夫链：** 生成一系列相互依赖的样本，系统地探索一个分布。

<span style="border:1px solid">**二者结合，使我们能够从复杂的目标分布中随机抽样。** 为此，我们要找到一种构造马尔可夫链的方法，使这条链的平稳分布恰好是我们的目标分布。有了这样的链，我们就任意选取一个起点，把这条链迭代很多（很多）次。最终，生成的样本看起来就像是从目标分布中抽取的。</span>

### 3.4 蒙特卡洛抽样示例

- 蒙特卡洛抽样用随机样本近似计算难以精确求得的量，尤其是积分、概率和期望。
- 举例来说，假设我们想估计一个半径为 $5$、内接于 $10 \times 10$ 正方形的圆的面积。
- 基本思路如下。
  1. 从正方形内均匀抽取一些点；
  2. 检查每个点是否落在圆内；
  3. 根据落在圆内的点所占的比例估计圆的面积。

**结果**

- 圆的精确面积为

  $$
  A = \pi r^2 = 25\pi \approx 78.54.
  $$
- 蒙特卡洛估计值可能是 $78.37$，与真值非常接近。
- 几何只是这个例子的背景，这里要说明的是**如何利用随机抽样来近似难以或不便直接计算的量**。

![蒙特卡洛估计圆的面积](../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E6%8F%92%E5%9B%BE/L12/e4bb8f-023-1.png)

### 3.5 从目标分布中抽样

### 3.6 简单情形：目标累积分布函数已知

- 假设我们想从某个目标分布中抽取样本，且已知其累积分布函数（CDF）。
- 为此，我们先从均匀分布 $U[0,1]$ 中抽样，再用累积分布函数的反函数将这些样本转换为目标分布的样本。
- 这种方法称为**概率积分变换**。

<span style="display:inline-block;width:100%;text-align:center;border:1px solid">若 $U\sim U[0,1]$，则 $Y=F^{-1}(U)$ 的分布为 $F$。</span>

**一个例子**

- 假设目标分布为正态分布。
- 我们先从 $U[0,1]$ 中生成随机样本。
- 然后用正态分布累积分布函数的反函数对这些样本进行映射。

![均匀分布 U［0,1］ 的样本](../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E6%8F%92%E5%9B%BE/L12/e4bb8f-027-1.png)

- 使用目标分布累积分布函数的反函数得到样本。
- **灰色竖线表示映射到累积分布函数曲线上的均匀分布样本。**
- 我们从 $y$ 轴上在 $[0,1]$ 内均匀分布的随机值出发，在正态分布的累积分布函数曲线上找到对应的 $x$ 值，从而完成变换。

![目标累积分布函数（正态分布）](../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E6%8F%92%E5%9B%BE/L12/e4bb8f-028-1.png)

- 变换后，样本在 $x$ 轴上不再均匀分布。
- 中心附近样本较多，两侧尾部较少。
- 这反映了正态分布的形状。

![变换为目标分布后的样本](../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E6%8F%92%E5%9B%BE/L12/e4bb8f-029-1.png)

**一个例子——10000 个样本**

![均匀分布 U［0,1］ 的样本](../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E6%8F%92%E5%9B%BE/L12/e4bb8f-030-1.png)

![目标累积分布函数（正态分布）](../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E6%8F%92%E5%9B%BE/L12/e4bb8f-031-1.png)

![变换为目标分布后的样本](../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E6%8F%92%E5%9B%BE/L12/e4bb8f-032-1.png)

### 3.7 目标累积分布函数未知时：拒绝抽样

- 由于目标累积分布函数未知或难以求逆，通常无法直接用其反函数抽样。
- **拒绝抽样**是一种蒙特卡洛方法，利用较简单的提议分布从较复杂的目标分布中抽样。
- 这里也借它引入**接受与拒绝的判断逻辑**，Metropolis–Hastings 方法中也会用到这种判断思路。
- 步骤如下：
  1. 选择一个易于抽样的提议分布 $q(x)$。
  2. 选择一个常数 $M$，使得对所有 $x$ 都有 $p(x)\le Mq(x)$。
  3. 从 $q(x)$ 中生成候选样本。
  4. 按规则决定是否接受每个候选样本。

**常数 $M$ 的作用**

- 常数 $M$ 对提议密度 $q(x)$ 进行缩放，使缩放后的密度在各处都不小于目标密度 $p(x)$：
  $$
  p(x)\le Mq(x),\qquad \forall x.
  $$
- 例子：
  - 目标密度为标准正态密度 $p(x)$。
  - 提议密度为 $[-3,3]$ 上的均匀分布密度，因此在该区间内 $q(x)=1/6$。
- 由于正态密度在 $x=0$ 处达到最大值，
  $$
  M\ge\frac{p(0)}{q(0)}=\frac{1/\sqrt{2\pi}}{1/6}=\frac{6}{\sqrt{2\pi}}\approx 2.42.
  $$

![提议分布与目标分布](../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E6%8F%92%E5%9B%BE/L12/e4bb8f-035-1.png)

- $M$ 选得过大会降低拒绝抽样的效率。
- 在下图中，$M = 4$ 把提议密度放大得过多，因此许多候选样本未被接受。

![提议分布与目标分布](../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E6%8F%92%E5%9B%BE/L12/e4bb8f-036-1.png)

### 3.8 样本的接受与拒绝

- 对于每个候选样本 $x \sim q(x)$，生成 $u \sim U[0,1]$。
- 若满足下式，则接受 $x$。

  $$
  u \le \frac{p(x)}{Mq(x)}.
  $$

- $u \le \frac{p(x)}{Mq(x)}$ 表示该样本的概率密度低于目标分布的密度，因此应接受该样本。

![标准正态分布的拒绝采样示意图](../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E6%8F%92%E5%9B%BE/L12/e4bb8f-037-1.png)

- 从提议分布抽样，再按规则筛选，留下的样本就服从目标分布。
- 拒绝抽样与 MCMC 是不同的方法。其接受－拒绝逻辑是 Metropolis–Hastings 方法的重要先导。

![标准正态分布的拒绝采样](../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E6%8F%92%E5%9B%BE/L12/e4bb8f-038-1.png)

**为什么有效？数学证明**

- 在拒绝抽样中，给定接受这一事件，样本的条件密度为

  $$
  h\left(x\,\middle|\,u \le \frac{p(x)}{Mq(x)}\right),
  $$

  关键结果是，这个条件密度等于目标密度 $p(x)$。
- 讲义中给出了证明。

**我们来推导。**

### 3.9 马尔可夫链基础

**马尔可夫链的概念**

<span style="display:inline-block;border:1px solid">**马尔可夫链是一个随机过程，按给定的转移概率在状态之间转移。**</span>

- **状态**是系统可能取到的值，即 $S = \{s_1,s_2,\ldots,s_n\}$。
- **转移概率矩阵 $\mathbf{P}$** 是一个 $n \times n$ 矩阵，其中每个元素 $P_{ij}$ 给出从状态 $s_i$ 转移到状态 $s_j$ 的概率。

  $$
  \mathbf{P} = \begin{bmatrix}
  P_{11} & P_{12} & \cdots & P_{1n} \\
  P_{21} & P_{22} & \cdots & P_{2n} \\
  \vdots & \vdots & \ddots & \vdots \\
  P_{n1} & P_{n2} & \cdots & P_{nn}
  \end{bmatrix}.
  $$

**无记忆性与平稳分布**

- 马尔可夫链具有**无记忆性**。

  $$
  P(X_{n+1} = x \mid X_n = x_n, X_{n-1} = x_{n-1}, \ldots, X_0 = x_0) = P(X_{n+1} = x \mid X_n = x_n).
  $$

- **平稳分布** $\pi$ 是各状态上的概率分布，经过一步转移后保持不变。

  $$
  \pi\mathbf{P} = \pi.
  $$

- 这里 $\pi = [\pi_1,\ldots,\pi_n]$ 是一个行向量。
- 展开矩阵方程 $\pi\mathbf{P} = \pi$，得到

  $$
  \begin{aligned}
  \pi_1 &= \pi_1 P_{11} + \pi_2 P_{21} + \cdots + \pi_n P_{n1}, \\
  \pi_2 &= \pi_1 P_{12} + \pi_2 P_{22} + \cdots + \pi_n P_{n2}, \\
  &\vdots \\
  \pi_n &= \pi_1 P_{1n} + \pi_2 P_{2n} + \cdots + \pi_n P_{nn}.
  \end{aligned}
  $$

- $\pi$ 中所有元素之和为 1。
- 如果链不可约且非周期，则平稳分布唯一。

### 3.10 三状态马尔可夫链示例

- 考虑晴天、雨天和阴天三种天气状态。
- 它们的转移矩阵为

  $$
  \mathbf{P} = \begin{bmatrix}
  0.8 & 0.1 & 0.1 \\
  0.2 & 0.5 & 0.3 \\
  0.4 & 0.2 & 0.4
  \end{bmatrix}.
  $$

- 求解 $\pi\mathbf{P} = \pi$，得到平稳分布

  $$
  \pi = [0.6,0.2,0.2].
  $$

- 因此，长期来看，这条链处于晴天状态的时间占 60%，处于雨天和阴天状态的时间各占 20%。

![三种天气状态的转移图](../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E6%8F%92%E5%9B%BE/L12/e4bb8f-044-1.png)

**收敛到平稳分布**

- 从不同的初始分布出发，链的状态分布收敛到同一个平稳分布。
- 这正是 MCMC 所追求的性质。运行足够长时间后，抽取的样本应当很少受起点影响。

![收敛到平稳分布](../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E6%8F%92%E5%9B%BE/L12/e4bb8f-045-1.png)

### 3.11 细致平衡条件

- **细致平衡条件**比平稳性更强。

  $$
  \pi_i P(i,j) = \pi_j P(j,i), \qquad \forall i,j.
  $$

- 它表示从状态 $i$ 到状态 $j$ 的概率流恰好与从 $j$ 到 $i$ 的概率流相抵。
- 由此达到平衡，每对状态之间的净概率流均为零。
- 有些马尔可夫链不满足细致平衡。
- 细致平衡是平稳性的**充分**条件，并非必要条件。
- 满足细致平衡的马尔可夫链称为**可逆**马尔可夫链。

<span style="display:inline-block;border:1px solid">不可逆链也可以有平稳分布。细致平衡尤其有用，因为它为我们提供了一种便于设计 MCMC 算法的方法。</span>

**细致平衡蕴含平稳性**

- 从下式出发

  $$
  \pi_i P(i,j) = \pi_j P(j,i), \qquad \forall i,j,
  $$

  对 $i$ 求和，即可得到平稳性条件

  $$
  \pi \mathbf{P} = \pi.
  $$
- 讲义中给出了推导。
- 这一点对 MCMC 至关重要，因为它提供了一种可行的做法：**构造转移，使其相对于目标分布满足细致平衡。**

**我们来推导一下。**

## 4. Metropolis–Hastings

### 4.1 方法概述

- 在贝叶斯统计中，我们的目标是求出后验。
  $$
  p(\boldsymbol{\theta}\mid X)=\frac{p(X\mid\boldsymbol{\theta})p(\boldsymbol{\theta})}{\int p(X\mid\boldsymbol{\theta})p(\boldsymbol{\theta})\,d\boldsymbol{\theta}}.
  $$
- 我们的目标分布是后验分布 $p(\boldsymbol{\theta}\mid X)$，即 $\pi(\boldsymbol{\theta})=p(\boldsymbol{\theta}\mid X)$，并以 $\boldsymbol{\theta}$ 为状态。
- 你可能马上会问，由于 $\int p(X\mid\boldsymbol{\theta})p(\boldsymbol{\theta})\,d\boldsymbol{\theta}$ 很难计算，我们其实并不知道 $p(\boldsymbol{\theta}\mid X)$，只知道 $p(X\mid\boldsymbol{\theta})p(\boldsymbol{\theta})$，而这个量在所有状态上的和不为 1，因此还不是概率分布。确实如此。不过我们暂且不考虑这个问题，仍将 $p(\boldsymbol{\theta}\mid X)$ 作为目标分布。

<span style="display:inline-block;border:1px solid">设计一条平稳分布为 $p(\boldsymbol{\theta}\mid X)$ 的马尔可夫链。当链的状态分布接近平稳分布后，就可以用它生成的样本进行统计推断。</span>

**利用细致平衡条件**

- 我们可以利用**细致平衡条件**来确保 $p(\boldsymbol{\theta}\mid X)$ 是这条链的平稳分布。
- 细致平衡要求下式成立。
  $$
  \pi(\boldsymbol{\theta})Q(\boldsymbol{\theta}'\mid\boldsymbol{\theta})=\pi(\boldsymbol{\theta}')Q(\boldsymbol{\theta}\mid\boldsymbol{\theta}'),
  $$
  其中 $Q(\boldsymbol{\theta}'\mid\boldsymbol{\theta})$ 是从 $\boldsymbol{\theta}$ 到 $\boldsymbol{\theta}'$ 的转移概率。
- **随便选一个 $Q$ 就行吗？**

<span style="display:inline-block;border:1px solid">**当然不行！** 随便选一个转移矩阵 $\mathbf{Q}$ 无法满足细致平衡，即 $\pi(\boldsymbol{\theta})Q(\boldsymbol{\theta}'\mid\boldsymbol{\theta})\ne\pi(\boldsymbol{\theta}')Q(\boldsymbol{\theta}\mid\boldsymbol{\theta}')$。</span>

- 我们必须仔细设计 $\mathbf{Q}$，由此引出 **Metropolis–Hastings 算法**。

### 4.2 Metropolis–Hastings 的核心

- 在 MCMC 中，我们从一个**随机选取的**提议矩阵 $\mathbf{Q}$ 开始。
- 由于单凭 $\mathbf{Q}$ 无法满足细致平衡，我们用**接受－拒绝抽样**对它加以修正，以确保满足细致平衡。具体怎么做？
- 从 $\pi(\boldsymbol{\theta})Q(\boldsymbol{\theta}'\mid\boldsymbol{\theta})\ne\pi(\boldsymbol{\theta}')Q(\boldsymbol{\theta}\mid\boldsymbol{\theta}')$ 出发，将右边乘以左边，再将左边乘以右边，得到下式。
  $$
  \pi(\boldsymbol{\theta})Q(\boldsymbol{\theta}'\mid\boldsymbol{\theta})\times[\pi(\boldsymbol{\theta}')Q(\boldsymbol{\theta}\mid\boldsymbol{\theta}')]=\pi(\boldsymbol{\theta}')Q(\boldsymbol{\theta}\mid\boldsymbol{\theta}')\times[\pi(\boldsymbol{\theta})Q(\boldsymbol{\theta}'\mid\boldsymbol{\theta})].
  $$

- 定义 $\alpha(\boldsymbol{\theta}'\mid\boldsymbol{\theta})\equiv\pi(\boldsymbol{\theta}')Q(\boldsymbol{\theta}\mid\boldsymbol{\theta}')$ 和 $\alpha(\boldsymbol{\theta}\mid\boldsymbol{\theta}')\equiv\pi(\boldsymbol{\theta})Q(\boldsymbol{\theta}'\mid\boldsymbol{\theta})$，则有
  $$
  \pi(\boldsymbol{\theta})[Q(\boldsymbol{\theta}'\mid\boldsymbol{\theta})\alpha(\boldsymbol{\theta}'\mid\boldsymbol{\theta})]=\pi(\boldsymbol{\theta}')[Q(\boldsymbol{\theta}\mid\boldsymbol{\theta}')\alpha(\boldsymbol{\theta}\mid\boldsymbol{\theta}')].
  $$
- 定义 $\tilde{Q}(\boldsymbol{\theta}'\mid\boldsymbol{\theta})=Q(\boldsymbol{\theta}'\mid\boldsymbol{\theta})\alpha(\boldsymbol{\theta}'\mid\boldsymbol{\theta})$ 和 $\tilde{Q}(\boldsymbol{\theta}\mid\boldsymbol{\theta}')=Q(\boldsymbol{\theta}\mid\boldsymbol{\theta}')\alpha(\boldsymbol{\theta}\mid\boldsymbol{\theta}')$，则有
  $$
  \pi(\boldsymbol{\theta})\tilde{Q}(\boldsymbol{\theta}'\mid\boldsymbol{\theta})=\pi(\boldsymbol{\theta}')\tilde{Q}(\boldsymbol{\theta}\mid\boldsymbol{\theta}').
  $$
- 如果选用 $\tilde{\mathbf{Q}}$ 作为转移矩阵，就满足细致平衡条件。我们定义的 $\alpha$ 称为*接受概率*。
- Metropolis–Hastings 算法**实现了这一修正**。

**Metropolis–Hastings 算法**

<span style="display:inline-block;border:1px solid">**MH 算法的核心思想是按提议矩阵抽取候选状态，再按计算出的接受概率 $\alpha$ 决定是否接受该状态。**</span>

- 这里的 $\alpha$ 用于校正目标分布 $\pi$ 与提议分布 $Q$ 之间的差异，确保修正后的转移概率 $\tilde{Q}(\boldsymbol{\theta}'\mid\boldsymbol{\theta})$ 满足细致平衡条件。

### 4.3 接受概率 $\alpha$

- 从细致平衡条件出发，
  $$
  \pi(\boldsymbol{\theta})[Q(\boldsymbol{\theta}'\mid\boldsymbol{\theta})\alpha(\boldsymbol{\theta}'\mid\boldsymbol{\theta})]=\pi(\boldsymbol{\theta}')[Q(\boldsymbol{\theta}\mid\boldsymbol{\theta}')\alpha(\boldsymbol{\theta}\mid\boldsymbol{\theta}')],
  $$
- 我们可以推导出
  $$
  \frac{\alpha(\boldsymbol{\theta}'\mid\boldsymbol{\theta})}{\alpha(\boldsymbol{\theta}\mid\boldsymbol{\theta}')}=\frac{\pi(\boldsymbol{\theta}')Q(\boldsymbol{\theta}\mid\boldsymbol{\theta}')}{\pi(\boldsymbol{\theta})Q(\boldsymbol{\theta}'\mid\boldsymbol{\theta})}.
  $$
- 同时增大 $\pi(\boldsymbol{\theta})[Q(\boldsymbol{\theta}'\mid\boldsymbol{\theta})\alpha(\boldsymbol{\theta}'\mid\boldsymbol{\theta})]=\pi(\boldsymbol{\theta}')[Q(\boldsymbol{\theta}\mid\boldsymbol{\theta}')\alpha(\boldsymbol{\theta}\mid\boldsymbol{\theta}')]$ 两边的值，并保持细致平衡条件成立。
- **情况 1**。若 $\alpha(\boldsymbol{\theta}'\mid\boldsymbol{\theta})\leq\alpha(\boldsymbol{\theta}\mid\boldsymbol{\theta}')$，令 $\alpha(\boldsymbol{\theta}\mid\boldsymbol{\theta}')=1$，则有
  $$
  \alpha(\boldsymbol{\theta}'\mid\boldsymbol{\theta})=\frac{\pi(\boldsymbol{\theta}')Q(\boldsymbol{\theta}\mid\boldsymbol{\theta}')}{\pi(\boldsymbol{\theta})Q(\boldsymbol{\theta}'\mid\boldsymbol{\theta})}.
  $$
- **情况 2**。若 $\alpha(\boldsymbol{\theta}'\mid\boldsymbol{\theta})>\alpha(\boldsymbol{\theta}\mid\boldsymbol{\theta}')$，令 $\alpha(\boldsymbol{\theta}'\mid\boldsymbol{\theta})=1$，则有
  $$
  \alpha(\boldsymbol{\theta}\mid\boldsymbol{\theta}')=\frac{\pi(\boldsymbol{\theta})Q(\boldsymbol{\theta}'\mid\boldsymbol{\theta})}{\pi(\boldsymbol{\theta}')Q(\boldsymbol{\theta}\mid\boldsymbol{\theta}')}.
  $$
- 合并两种情况，得到接受概率
  $$
  \alpha(\boldsymbol{\theta}'\mid\boldsymbol{\theta})=\min\left(1,\frac{\pi(\boldsymbol{\theta}')Q(\boldsymbol{\theta}\mid\boldsymbol{\theta}')}{\pi(\boldsymbol{\theta})Q(\boldsymbol{\theta}'\mid\boldsymbol{\theta})}\right).
  $$

### 4.4 算法

1. 初始化：从初始状态 $\boldsymbol{\theta}_0$ 开始。
2. 提议步骤：根据当前状态 $\boldsymbol{\theta}_t$，使用提议分布 $Q(\boldsymbol{\theta}'\mid\boldsymbol{\theta}_t)$ 抽取一个候选状态 $\boldsymbol{\theta}'$。
3. 接受步骤：计算接受概率 $\alpha(\boldsymbol{\theta}'\mid\boldsymbol{\theta}_t)$。
  $$
  \alpha(\boldsymbol{\theta}'\mid\boldsymbol{\theta}_t)=\min\left(1,\frac{\pi(\boldsymbol{\theta}')Q(\boldsymbol{\theta}_t\mid\boldsymbol{\theta}')}{\pi(\boldsymbol{\theta}_t)Q(\boldsymbol{\theta}'\mid\boldsymbol{\theta}_t)}\right).
  $$
4. 接受或拒绝：生成一个均匀随机数 $u\sim U(0,1)$。若 $u\leq\alpha(\boldsymbol{\theta}'\mid\boldsymbol{\theta}_t)$，则接受新状态，否则保留当前状态。
5. 迭代：将步骤 2–4 重复多次，生成一个样本序列。

**接受与拒绝的作用**

- 在 Metropolis–Hastings（MH）算法中，**是否接受候选状态的判断**是得到目标分布的关键。
- 仅根据提议分布 $Q$ 做蒙特卡洛抽样，无法得到服从目标分布的样本。
- 通过计算**接受概率**并据此接受或拒绝候选状态，我们就能把提议概率修正为满足**细致平衡条件**的转移概率。
- 这保证马尔可夫链收敛到目标分布。

### 4.5 示例：两状态马尔可夫链

- **目标分布**：$\pi(\theta_1)=0.6$，$\pi(\theta_2)=0.4$。
- **提议分布**：$Q(\theta_1\mid\theta_2)=Q(\theta_2\mid\theta_1)=0.5$。
- 该提议分布对应的平稳分布为 $(0.5,0.5)$，与我们所希望的 $(0.6,0.4)$ 不同。
- 由接受概率公式可得
  $$
  \alpha(\theta_2\mid\theta_1)=\frac{2}{3},\qquad\alpha(\theta_1\mid\theta_2)=1.
  $$

**结合 $Q$ 和 $\alpha$**

- 回顾一下，正确的转移概率为 $\tilde{Q}(\theta_2\mid\theta_1)=Q(\theta_2\mid\theta_1)\alpha(\theta_2\mid\theta_1)$ 和 $\tilde{Q}(\theta_1\mid\theta_2)=Q(\theta_1\mid\theta_2)\alpha(\theta_1\mid\theta_2)$。

<span style="border:1px solid;display:inline-block">**在 MH 算法中，使用 $Q$ 抽取状态，再用 $\alpha$ 决定是否接受抽到的状态，实际上就是计算这两个概率的乘积，即 $Q(\theta_2\mid\theta_1)\times\alpha(\theta_2\mid\theta_1)$ 或 $Q(\theta_1\mid\theta_2)\times\alpha(\theta_1\mid\theta_2)$。**</span>

- $Q$ 通过提议步骤实现。
- $\alpha$ 通过判断是否接受候选状态来实现，即生成 $u\sim U(0,1)$，并检查是否满足 $u\leq\alpha$。

**调整后的转移概率**

- 调整后，新的转移概率为
  $$
  Q(\theta_2\mid\theta_1)\alpha(\theta_2\mid\theta_1)=\frac{1}{3},\qquad Q(\theta_1\mid\theta_2)\alpha(\theta_1\mid\theta_2)=\frac{1}{2}.
  $$
- 修正后的转移概率相对于目标分布满足细致平衡条件。
  $$
  \frac{1}{3}\times0.6=\frac{1}{2}\times0.4.
  $$
- 这保证马尔可夫链收敛到目标分布。

**比较**

|  | 基本方法 | MCMC |
| --- | --- | --- |
| **目标** | 从复杂的目标分布 $f(x)$ 中生成样本 | 从复杂的目标分布 $\pi(\boldsymbol{\theta})=p(\boldsymbol{\theta}\mid x)$ 中生成样本 |
| **提议分布** | 易于抽样的简单分布 $g(x)$ | 依赖于当前状态 $\boldsymbol{\theta}$ 的提议分布 $Q(\boldsymbol{\theta}'\mid\boldsymbol{\theta})$ |
| **候选样本** | 从 $g(x)$ 生成的 $x^\star$ | 从 $Q(\boldsymbol{\theta}'\mid\boldsymbol{\theta})$ 生成的 $\boldsymbol{\theta}'$ |
| **接受概率** | $\alpha=\frac{f(x^\star)}{M\cdot g(x^\star)}$ | $\alpha=\min\left(1,\frac{\pi(\boldsymbol{\theta}')Q(\boldsymbol{\theta}\mid\boldsymbol{\theta}')}{\pi(\boldsymbol{\theta})Q(\boldsymbol{\theta}'\mid\boldsymbol{\theta})}\right)$ |
| **均匀随机变量** | $u\sim U(0,1)$ | $u\sim U(0,1)$ |

|  |  |  |
| --- | --- | --- |
| **接受条件** | 若 $u\leq\alpha$，则接受 $x^\star$，否则拒绝 $x^\star$ | 若 $u\leq\alpha$，则接受 $\boldsymbol{\theta}'$，否则停留在 $\boldsymbol{\theta}$ |
| **目标分布** | $f(x)$：我们希望从中生成样本的分布 | $\pi(\boldsymbol{\theta})$：贝叶斯统计中的后验分布 |
| **样本独立性** | 每个样本 $x^\star$ 都与此前的样本相互独立 | 每个样本 $\boldsymbol{\theta}'$ 都依赖于当前状态 $\boldsymbol{\theta}$ |
| **迭代** | 生成候选样本，直到接受的样本达到所需数量 | 逐步更新状态，使马尔可夫链的状态分布收敛到目标分布 |
| **探索机制** | 直接从提议分布抽样 | 利用马尔可夫链探索目标分布的空间。这条链被设计为收敛到平稳分布 $\pi(\boldsymbol{\theta})$ |

### 4.6 为什么无需计算边际似然也能使用 MCMC

**一个重要问题**

- 我们还有一个问题需要解决。
- 在贝叶斯推断中，后验为
  $$
  p(\theta\mid X)=\frac{p(X\mid\theta)p(\theta)}{\int p(X\mid\theta)p(\theta)d\theta}.
  $$
- 但我们之所以需要 MCMC，往往正是因为分母难以计算。
- 那么，在后验分布的显式形式未知时，Metropolis–Hastings 算法如何使用后验分布？

<span style="border:1px solid;display:inline-block">**答案：归一化常数在接受比中约掉了。**</span>

**接受概率**

- MH 算法的接受概率为
  $$
  \alpha(\theta'\mid\theta)=\min\left(1,\frac{\pi(\theta')Q(\theta\mid\theta')}{\pi(\theta)Q(\theta'\mid\theta)}\right).
  $$
- 现在写成
  $$
  \pi(\theta)=p(\theta\mid X)=\frac{p(X\mid\theta)p(\theta)}{\int p(X\mid\theta)p(\theta)\,d\theta}.
  $$

**约去边际似然**

- 将后验代入接受比，得到
  $$
  \alpha(\theta'\mid\theta)=\min\left(1,\frac{\frac{p(X\mid\theta')p(\theta')}{\int p(X\mid\vartheta)p(\vartheta)\,d\vartheta}Q(\theta\mid\theta')}{\frac{p(X\mid\theta)p(\theta)}{\int p(X\mid\vartheta)p(\vartheta)\,d\vartheta}Q(\theta'\mid\theta)}\right).
  $$
- 分母约去后得到
  $$
  \alpha(\theta'\mid\theta)=\min\left(1,\frac{p(X\mid\theta')p(\theta')Q(\theta\mid\theta')}{p(X\mid\theta)p(\theta)Q(\theta'\mid\theta)}\right).
  $$
- 因此，我们只需知道后验**的未归一化形式**。

## 5. 为什么 MCMC 对投资组合构建很重要

### 5.1 后验已知的简单示例

- 从一个已知精确后验的例子入手，可以验证 MCMC 能否复现正确结果。
- 作如下假设。
  - 先验分布为 $\mu \sim \mathcal{N}(\mu_0,\tau^2)$。
  - 似然模型为 $x_i \sim \mathcal{N}(\mu,\sigma^2)$，其中 $\sigma^2$ 已知。
- 此时，后验分布也是正态分布。

  $$
  \mu\mid X \sim \mathcal{N}\left(\frac{\frac{\mu_0}{\tau^2}+\frac{n\bar{x}}{\sigma^2}}{\frac{1}{\tau^2}+\frac{n}{\sigma^2}},\frac{1}{\frac{1}{\tau^2}+\frac{n}{\sigma^2}}\right).
  $$

- 我们仍然可以运行 Metropolis–Hastings 算法，例如采用如下提议分布。

  $$
  Q(\mu'\mid\mu)=\mathcal{N}(\mu,\sigma^2_{\text{proposal}}).
  $$

|  | 均值 | 标准差 |
|---|---:|---:|
| 理论值 | 4.212 | 0.272 |
| MH | 4.217 | 0.295 |

- MH 给出的近似结果接近精确后验。
- 这让我们更有把握进一步处理无法得到闭式后验分布的模型。

![理论后验分布与 MH 近似对比](../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E6%8F%92%E5%9B%BE/L12/e4bb8f-077-1.png)

**投资组合构建**

- 在实践中，构建投资组合往往需要估计以下各项。
  - 预期收益率
  - 因子风险溢价
  - 潜在状态
  - 模型纳入概率
  - 信号和参数的不确定性
- 在简单的高斯模型中，其中一些量可以用解析方法处理。
- 在更复杂的模型中，这些量难以用解析方法处理。
- MCMC 让我们能够近似完整的后验，从而在后续决策中纳入参数不确定性。

### 5.2 示例：金融预测变量的贝叶斯变量选择

- 在预测收益率和构建投资组合时，我们通常从许多候选预测变量入手。
  - 公司特征
  - 宏观经济变量
  - 估值比率
  - 技术分析信号
  - 基于因子的预测变量
- 一个核心问题是，**这些预测变量中哪些真正有用？**
- 这与实证资产定价中的一项争论密切相关。预期收益率究竟是由大量弱效应驱动，还是由少数真正重要的信号驱动？
- 贝叶斯变量选择提供了一种利用数据对这种不确定性建模的方法。
- 从本学期开始，我们就一直在讨论因子模型和预期收益率预测。
- 文献中反复讨论，以下哪种情形能解释收益率的横截面差异。
  - 大量作用较弱的因子和特征
  - 由少数真正相关的驱动因素构成的稀疏集合
- 从建模的角度看，这就成为一个变量选择问题。
- 贝叶斯方法的吸引力在于，我们无需事先确定哪些预测变量重要。
- 它让数据更新后验纳入概率。

### 5.3 spike-and-slab 回归

- **spike-and-slab 回归**是贝叶斯变量选择的一种标准方法。
- 引入二元纳入指示变量。

  $$
  \boldsymbol{\gamma}=[\gamma_1,\gamma_2,\ldots,\gamma_p]^\top,
  $$

  两种取值分别表示。
  - $\gamma_j=1$ 表示纳入预测变量 $j$。
  - $\gamma_j=0$ 表示排除预测变量 $j$。
- 一种简单的先验分布是

  $$
  \gamma_j\sim\operatorname{Bernoulli}(0.5),
  $$

  即纳入和排除的先验概率相同。
- 如果纳入某个预测变量，可以给它的回归系数设一个较宽的正态先验。
- 该先验分布由两部分组成。
  - **spike**将概率质量集中在零附近，倾向于排除变量。
  - **slab**允许被纳入的预测变量具有非零效应。
- 这样得到的模型既鼓励稀疏性，也允许在数据支持时出现有意义的非零效应，因而具有灵活性。
- 在金融预测问题中，当许多候选信号含有噪声或彼此冗余时，这种做法很有用。

![尖峰－平板先验示意图](../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E6%8F%92%E5%9B%BE/L12/e4bb8f-082-1.png)

**响应变量的似然**

- 假设响应变量 $y_i$ 的模型为

  $$
  y_i\sim\mathcal{N}(x_i^\top\beta^\star,\sigma_y^2),
  $$

  其中

  $$
  \beta^\star=\gamma\odot\beta
  $$

  且 $\odot$ 表示逐元素相乘。
- 纳入指示向量 $\gamma$ 决定哪些预测变量在模型中起作用。
- 例如，考虑以下情形。
  - 假设有 10 个候选变量。
  - 只有前三个变量真正影响响应变量，其参数为 $\beta=[5,-2,3]^\top$。
- 目标是从数据中恢复这一稀疏结构。

### 5.4 为什么这里需要 MCMC

- 在 spike-and-slab 模型中，后验分布通常定义在以下变量上。
  - 连续回归系数 $\beta$
  - 离散纳入指示变量 $\gamma$
- 得到的后验维度高，且有多个峰，难以用解析方法处理。
- 通常无法得到后验汇总量的闭式表达式。
- 可以用 MCMC 探索这个后验，并估计以下各项。
  - 后验纳入概率
  - 系数的后验均值
  - 众多候选预测变量集合所对应的模型不确定性

**结果**

![后验汇总结果](../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E6%8F%92%E5%9B%BE/L12/e4bb8f-085-1.png)

|  | 均值 | 标准差 | HDI 3% | HDI 97% | 均值的蒙特卡洛标准误 | 标准差的蒙特卡洛标准误 | 主体有效样本量 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gamma[0]` | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | 4000.0 |
| `gamma[1]` | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | 4000.0 |
| `gamma[2]` | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | 4000.0 |
| `gamma[3]` | 0.018 | 0.134 | 0.000 | 0.000 | 0.008 | 0.006 | 289.0 |
| `gamma[4]` | 0.017 | 0.129 | 0.000 | 0.000 | 0.003 | 0.002 | 1439.0 |
| `gamma[5]` | 0.025 | 0.155 | 0.000 | 0.000 | 0.011 | 0.008 | 202.0 |
| `gamma[6]` | 0.067 | 0.250 | 0.000 | 1.000 | 0.015 | 0.011 | 283.0 |
| `gamma[7]` | 0.012 | 0.109 | 0.000 | 0.000 | 0.002 | 0.001 | 2643.0 |
| `gamma[8]` | 0.010 | 0.097 | 0.000 | 0.000 | 0.002 | 0.001 | 2760.0 |
| `gamma[9]` | 0.012 | 0.109 | 0.000 | 0.000 | 0.003 | 0.002 | 1783.0 |
| `beta[0]` | 4.932 | 0.112 | 4.720 | 5.133 | 0.002 | 0.002 | 2209.0 |
| `beta[1]` | -2.031 | 0.094 | -2.213 | -1.860 | 0.002 | 0.001 | 2070.0 |
| `beta[2]` | 2.940 | 0.095 | 2.760 | 3.115 | 0.002 | 0.001 | 3236.0 |
| `beta[3]` | -0.067 | 9.927 | -17.657 | 19.283 | 0.148 | 0.201 | 4509.0 |
| `beta[4]` | 0.356 | 10.057 | -16.858 | 19.029 | 0.299 | 0.256 | 1233.0 |
| `beta[5]` | -0.140 | 9.897 | -18.167 | 19.107 | 0.199 | 0.232 | 2606.0 |
| `beta[6]` | 0.014 | 9.482 | -17.938 | 17.816 | 0.135 | 0.195 | 4963.0 |
| `beta[7]` | 0.171 | 9.874 | -18.492 | 18.951 | 0.156 | 0.207 | 3900.0 |
| `beta[8]` | -0.123 | 9.851 | -19.136 | 17.437 | 0.142 | 0.184 | 4849.0 |
| `beta[9]` | -0.057 | 9.947 | -17.707 | 19.072 | 0.192 | 0.204 | 2663.0 |

## 6. 要点与展望

### 6.1 第 12 讲的主要要点

- 本讲的核心观点是，**贝叶斯方法在投资组合构建中有多实用，取决于能否完成模型所需的计算**。
- 在 Black–Litterman 模型等简单情形下，可以用闭式表达式进行后验更新。
- 然而，在结构更丰富的模型中，后验往往过于复杂，难以用解析方法处理。
- 马尔可夫链蒙特卡罗提供了一种实用的解决方法：
  - 构造一条马尔可夫链；
  - 使其平稳分布等于后验分布；
  - 并用链长期运行所获得的样本来近似所关心的贝叶斯量。
- 这样，理论上漂亮的贝叶斯投资组合模型也有了可行的计算方法。

**展望**

- 本讲重点介绍了如何用贝叶斯计算处理投资组合建模中的复杂后验。
- 在最后一讲，我们将讨论机器学习在投资组合管理中的应用，进入一个更广阔的前沿领域。
- 届时，重点将从贝叶斯模拟转向现代数据驱动方法，涉及：
  - 收益率预测；
  - 高维信号提取；
  - 非线性建模；
  - 以及投资组合设计的新方向。

<span style="display:inline-block;width:100%;text-align:center">*有问题吗？*</span>

*© 2024–2026 Chuan Shi · 香港中文大学（深圳）数据科学学院 · [英文课件](../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E5%8E%9F%E4%BB%B6/%E8%AF%BE%E4%BB%B6/STA4020_L12_Portfolio%20Construction%20III.pdf)*
