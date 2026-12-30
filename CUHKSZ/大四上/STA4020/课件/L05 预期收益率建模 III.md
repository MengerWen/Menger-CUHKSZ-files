**预期收益率建模 III：统计因子**

*STA4020 · 金融市场统计建模*  
**石川（Chuan Shi）** · 香港中文大学（深圳）数据科学学院 · 2026 年秋季

## 1. 课程路线图与本讲重点

### 1.1 本讲概览

$$
\underbrace{R_{i,t}^{e}=\beta_i^{\top}\boldsymbol{f}_t+e_{i,t}}_{\text{因子模型}}
\qquad\Longrightarrow\qquad
\underbrace{\boldsymbol{\Sigma}=\beta\Sigma_f\beta^{\top}+\Sigma_e}_{\text{协方差结构}}
$$

| 出发点 | 可观测因子路径 | 统计因子路径 |
| --- | --- | --- |
| 因子识别 | 经济含义标签与组合构建 | 协方差结构与潜在因子提取 |
| 代表性工具 | 组合排序 | PCA 与低秩近似 |
| 主要问题 | 我们应该构建哪个因子？ | 我们应该提取哪些共同变动？ |

*记号说明：* 为简化记号，除非另有说明，后文用 $R$ 表示超额收益率。当无风险利率恒定时，收益率与超额收益率具有相同的协方差矩阵。

**从第 4 讲到第 5 讲**

| 讲次 | 建模路径 | 核心对象 |
| --- | --- | --- |
| 第 4 讲 | 可观测因子／特设因子 | 经济含义标签、组合排序、可交易的因子组合 |
| 第 5 讲 | 潜在因子／统计因子 | 协方差结构、PCA、统计因子模型 |

- 第 4 讲：因子构建
- 第 5 讲：因子提取
- 可观测因子先设计、后检验。潜在因子先提取、后解释。

### 1.2 为什么使用统计因子？

| 实证难题 | 特设因子路径 | 统计因子路径 |
| --- | --- | --- |
| 许多资产同向变动 | 需要事先设定因子 | 让共同变动从数据中显现 |
| 协方差矩阵维度高 | 难以直接建模 | 用少数潜在成分近似协方差 |
| 可解释性与压缩之间的权衡 | 更容易给出因子的经济解释 | 统计压缩能力更强 |

**路线图**

| 章节 | 主要问题 |
| --- | --- |
| 主成分分析 | PCA 从收益率数据中提取什么？ |
| PCA 的优化表述 | 为什么特征向量能给出方差最大化问题的解？ |
| 资产定价中的 PCA | 主成分如何转化为潜在因子和因子载荷？ |
| 样本协方差、SVD 与计算 | 协方差、SVD 与降维有何联系？ |
| 最小二乘与低秩近似 | 为什么 PCA 也是一个矩阵重构问题？ |
| 风险溢价 PCA | 如何将一阶矩中的定价信息纳入 PCA？ |
| 经济目标与 IPCA | 特征或经济目标如何指导潜在因子估计？ |
| 超越 PCA 的新范式 | 为什么现代实证资产定价越来越关注对 $\beta$ 建模？ |

## 2. 主成分分析

### 2.1 因子模型回顾

- 资产 $i$ 在时点 $t$ 的超额收益率可以用下列线性模型表示：

  $$
  R_{i,t}=\boldsymbol{\beta}_i^{\top}\boldsymbol{f}_t+e_{i,t},
  $$

  其中，$K\times 1$ 向量 $\boldsymbol{\beta}_i$ 表示资产 $i$ 的因子载荷，$K\times 1$ 向量 $\boldsymbol{f}_t$ 表示时点 $t$ 的因子收益率，$e_{i,t}$ 是均值为零的特质误差，满足 $\mathbb{E}[e\mid\boldsymbol{f}]=0$。
- 计算等式两边各自的协方差矩阵，得到：

  $$
  \boldsymbol{\Sigma}=\boldsymbol{\beta}\boldsymbol{\Sigma}_f\boldsymbol{\beta}^{\top}+\boldsymbol{\Sigma}_e,
  $$

  其中，$\boldsymbol{\Sigma}$ 和 $\boldsymbol{\Sigma}_f$ 分别是资产收益率和因子收益率的协方差矩阵，$\boldsymbol{\Sigma}_e$ 是误差项的协方差矩阵。

<span style="display:inline-block;border:1px solid">因子模型形式简洁，难点在于识别因子。文献广泛讨论了两种主要的识别方法。</span>

**两种方法**

| 比较维度 | 可观测因子方法 | 潜在因子方法 |
| --- | --- | --- |
| 已知什么？ | 因子或因子载荷事先设定 | 因子和因子载荷均不可观测 |
| 出发点 | 经济标签、特征或投资组合构建 | 资产收益率的协方差结构 |
| 目标 | 构建具有经济解释的因子 | 从数据中提取主要的共同变动 |
| 代表性方法 | 排序与回归 | 主成分分析 |

<span style="display:inline-block;border:1px solid">主成分分析通过识别并保留捕捉最多方差的主成分，简化数据结构，并有助于揭示驱动资产收益率的潜在风险因子。</span>

### 2.2 直观解释

<span style="display:inline-block;border:1px solid">主成分分析是一种有效的统计方法，通过将数据转换到**新的坐标系**中来揭示数据集的内在结构。这一变换凸显了数据方差最大的方向（主成分）。</span>

- 应用主成分分析之前，必须从每个变量的观测值中减去该变量的均值，从而**将数据中心化**（即去均值）。
- 主成分分析可以视为对数据进行**旋转变换**。它找出数据点相对于中心的方差最大的方向。
- 这些主成分构成从收益率共同变动中提取的潜在统计因子。

![去均值前后的第一主成分](../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E6%8F%92%E5%9B%BE/L05/62e9fe-011-1.png)

### 2.3 数学推导

- 设有 $N$ 项资产，$N\times 1$ 随机向量 $\boldsymbol{R}=[R_1,\cdots,R_N]^{\top}$ 表示这些资产在给定期间的收益率，$N\times N$ 矩阵 $\boldsymbol{\Sigma}$ 表示协方差矩阵。
- 我们希望找到这 $N$ 项资产的一个线性组合，

  $$
  f_1=\boldsymbol{w}_1^{\top}\boldsymbol{R},
  $$

  使 $f_1$ 的方差最大。

<span style="display:inline-block;border:1px solid">构建出的 $f_1$ 有明确的解释。它可以看作由原来的 $N$ 项资产构成、权重为 $\boldsymbol{w}_1$ 的投资组合，而这个投资组合被解释为一个因子。</span>

- 我们总可以通过放大 $\boldsymbol{w}_1$ 来改变 $\operatorname{var}(f_1)$。因此，我们施加归一化约束 $\boldsymbol{w}_1^{\top}\boldsymbol{w}_1=1$。
- 优化问题为：

  $$
  \max_{\boldsymbol{w}_1}\quad \boldsymbol{w}_1^{\top}\boldsymbol{\Sigma}\boldsymbol{w}_1\qquad \text{约束条件为}\qquad \boldsymbol{w}_1^{\top}\boldsymbol{w}_1=1.
  $$

- 拉格朗日函数为：

  $$
  \mathcal{L}=\boldsymbol{w}_1^{\top}\boldsymbol{\Sigma}\boldsymbol{w}_1-\lambda_1\left(\boldsymbol{w}_1^{\top}\boldsymbol{w}_1-1\right).
  $$

- 一阶条件为：

  $$
  \boldsymbol{\Sigma}\boldsymbol{w}_1=\lambda_1\boldsymbol{w}_1.
  $$

<span style="display:inline-block;border:1px solid">$\boldsymbol{w}_1$ 是 $\boldsymbol{\Sigma}$ 的特征向量，$\lambda_1$ 是对应的特征值。由于我们希望最大化 $\operatorname{var}(f_1)$，所以 $\boldsymbol{w}_1$ 取最大特征值对应的特征向量。此时，$f_1=\boldsymbol{w}_1^{\top}\boldsymbol{R}$ 是方差最大的投资组合。</span>

### 2.4 主成分分析步骤

1. $\boldsymbol{R}$ 的第一主成分是线性组合

  $$
  f_1=\boldsymbol{w}_1^{\top}\boldsymbol{R}
  $$

  它在满足 $\boldsymbol{w}_1^{\top}\boldsymbol{w}_1=1$ 的条件下使 $\operatorname{var}(f_1)$ 最大。
2. $\boldsymbol{R}$ 的第二主成分是线性组合

  $$
  f_2=\boldsymbol{w}_2^{\top}\boldsymbol{R}
  $$

  它在满足 $\boldsymbol{w}_2^{\top}\boldsymbol{w}_2=1$ 且 $\boldsymbol{w}_2$ 与 $\boldsymbol{w}_1$ 正交的条件下使 $\operatorname{var}(f_2)$ 最大。
3. $\boldsymbol{R}$ 的第 $k$ 个主成分是线性组合

  $$
  f_k=\boldsymbol{w}_k^{\top}\boldsymbol{R}
  $$

  它在满足 $\boldsymbol{w}_k^{\top}\boldsymbol{w}_k=1$ 且 $\boldsymbol{w}_k$ 与 $\boldsymbol{w}_j$（$j=1,\cdots,k-1$）正交的条件下使 $\operatorname{var}(f_k)$ 最大。

**因子载荷**

- 由于这些因子通过主成分分析得到，学术文献通常将它们称为主成分因子（PC 因子）或统计因子。
- 对于因子 $k$，各资产的因子载荷 $\boldsymbol{\beta}_k=[\beta_{1k},\beta_{2k},\cdots,\beta_{Nk}]^{\top}$ 等于 $\boldsymbol{w}_k=[w_{1k},w_{2k},\cdots,w_{Nk}]^{\top}$。
- 原因如下：

  $$
  \beta_{ik}=\frac{\operatorname{cov}(R_i,f_k)}{\operatorname{var}(f_k)}=\frac{\operatorname{cov}\left(R_i,\sum_j w_{jk}R_j\right)}{\lambda_k}=\frac{\sum_j w_{jk}\operatorname{cov}(R_i,R_j)}{\lambda_k}.
  $$

- 根据特征向量的定义：

  $$
  \boldsymbol{\Sigma}\boldsymbol{w}_k=\lambda_k\boldsymbol{w}_k\quad\Rightarrow\quad\sum_j w_{jk}\operatorname{cov}(R_i,R_j)=\lambda_k w_{ik}.
  $$

  因此，

  $$
  \beta_{ik}=\frac{\lambda_k w_{ik}}{\lambda_k}=w_{ik},\qquad i=1,\cdots,N.
  $$

### 2.5 样本外表现（KNS2020）

![50 个异象投资组合及其主成分](../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E6%8F%92%E5%9B%BE/L05/62e9fe-016-1.png)

**主成分分析的局限性**

- 如果因子收益率序列 $\boldsymbol{f}$ 的均值非零，就可以用因子的平均收益率估计因子风险溢价，再用它为资产定价。
- 从主成分分析的出发点来看，构建这些因子时，我们只使用了原始数据相对于其均值的二阶中心矩信息，即方差，没有显式使用一阶矩信息。
- 此外，我们仅根据资产收益率数据构建主成分因子，完全忽略了与收益率相关的其他信息，例如公司特征。

<span style="display:inline-block;border:1px solid">这些局限性促使人们发展出风险溢价主成分分析、含经济目标的主成分分析和工具变量主成分分析（IPCA）等扩展方法。</span>

## 3. 最佳低秩近似

### 3.1 降维

- 主成分分析（PCA）旨在仅用少数几个主成分，尽可能多地解释原始数据的变异。实际应用中，我们通常只保留前 $K$ 个主成分。
- 这给出了中心化收益率矩阵的一个低秩近似：

  $$
  \tilde{\mathbf{R}} = \tilde{\mathbf{F}}_K\boldsymbol{\Lambda}_K^{\top} + \mathbf{E},
  $$

  其中，$\tilde{\mathbf{R}}$ 是 $T\times N$ 的中心化收益率矩阵，$\boldsymbol{\Lambda}_K$ 是由前 $K$ 个因子载荷向量组成的 $N\times K$ 矩阵，$\tilde{\mathbf{F}}_K = \tilde{\mathbf{R}}\boldsymbol{\Lambda}_K$ 是由因子取值组成的 $T\times K$ 矩阵，$\mathbf{E}$ 是近似误差。

<span style="display:inline-block;border:1px solid;padding:0.25em">PCA 用 $K$ 维潜在因子来表示原本由全部 $N$ 项资产的收益率构成的高维空间，其中通常有 $K\ll N$。</span>

**将 PCA 视为回归问题**

- 将 $\tilde{\mathbf{R}} = \tilde{\mathbf{F}}_K\boldsymbol{\Lambda}_K^{\top} + \mathbf{E}$ 视为矩阵形式的线性回归模型。
- 给定因子载荷矩阵 $\boldsymbol{\Lambda}_K$，通过最小化重构误差求出因子取值：

  $$
  \min_{\tilde{\mathbf{F}}_K}\lVert\mathbf{E}\rVert_F^2 = \min_{\tilde{\mathbf{F}}_K}\left\lVert\tilde{\mathbf{R}} - \tilde{\mathbf{F}}_K\boldsymbol{\Lambda}_K^{\top}\right\rVert_F^2.
  $$

- 最小二乘解为

  $$
  \tilde{\mathbf{F}}_K = \tilde{\mathbf{R}}\boldsymbol{\Lambda}_K\left(\boldsymbol{\Lambda}_K^{\top}\boldsymbol{\Lambda}_K\right)^{-1}.
  $$

  当 $\boldsymbol{\Lambda}_K$ 的各列为标准正交向量时，上式简化为

  $$
  \tilde{\mathbf{F}}_K = \tilde{\mathbf{R}}\boldsymbol{\Lambda}_K.
  $$

- 在中心化收益率矩阵的所有秩为 $K$ 的近似中，PCA 给出的近似使残差矩阵的 Frobenius 范数最小：

  $$
  \min_{\boldsymbol{\Lambda}_K,\tilde{\mathbf{F}}_K}\left\lVert\tilde{\mathbf{R}} - \tilde{\mathbf{F}}_K\boldsymbol{\Lambda}_K^{\top}\right\rVert_F^2.
  $$

- 当按特征值从大到小选取样本协方差矩阵的前 $K$ 个特征向量作为 $\boldsymbol{\Lambda}_K$ 的各列时，拟合矩阵

  $$
  \hat{\mathbf{R}}_K = \tilde{\mathbf{F}}_K\boldsymbol{\Lambda}_K^{\top}
  $$

  就是 $\tilde{\mathbf{R}}$ 的最佳秩 $K$ 近似。

<span style="display:inline-block;border:1px solid;padding:0.25em">**这是一个基本结果。PCA 得到的解既使方差最大，也给出了矩阵近似问题的最小二乘解。**</span>

### 3.2 PCA 与交替最小二乘法

<span style="display:inline-block;border:1px solid;padding:0.25em">交替最小二乘法（ALS）是一种求解矩阵最小二乘问题的迭代优化方法。在 PCA 中，可以用它反复更新因子载荷矩阵 $\boldsymbol{\Lambda}_K$ 和因子矩阵 $\tilde{\mathbf{F}}_K$，直至收敛。</span>

- 初始化 $\boldsymbol{\Lambda}_K$ 和 $\tilde{\mathbf{F}}_K$。
- 用最小二乘法交替更新这两个矩阵：
  - 固定 $\boldsymbol{\Lambda}_K$，求解 $\tilde{\mathbf{F}}_K$。
  - 固定 $\tilde{\mathbf{F}}_K$，求解 $\boldsymbol{\Lambda}_K$。
- 如果算法收敛到全局最优解，所得解就与 PCA 的低秩近似一致。

**问题 1：正交化**

- 给定 $\tilde{\mathbf{F}}_K$，因子载荷矩阵的最小二乘更新为

  $$
  \boldsymbol{\Lambda}_K^{LS} = \tilde{\mathbf{R}}^{\top}\tilde{\mathbf{F}}_K^{LS}\left[\left(\tilde{\mathbf{F}}_K^{LS}\right)^{\top}\tilde{\mathbf{F}}_K^{LS}\right]^{-1}.
  $$

- 但这一步更新无法保证 $\boldsymbol{\Lambda}_K^{LS}$ 的各列相互正交。
- 一个自然的做法是在每次更新后加入一步正交化，使 $\boldsymbol{\Lambda}_K^{LS}$ 的各列构成同一列空间的一组正交基。

**问题 2：旋转**

- 将 $\boldsymbol{\Lambda}_K^{LS}$ 正交化后，因子矩阵的最小二乘更新为

  $$
  \tilde{\mathbf{F}}_K^{LS} = \tilde{\mathbf{R}}\boldsymbol{\Lambda}_K^{LS}\left[\left(\boldsymbol{\Lambda}_K^{LS}\right)^{\top}\boldsymbol{\Lambda}_K^{LS}\right]^{-1}.
  $$

- 这一步更新无法保证 $\tilde{\mathbf{F}}_K^{LS}$ 的协方差矩阵为对角矩阵，也不保证对角元素按降序排列。
- 原因在于旋转不变性：

  $$
  \left(\tilde{\mathbf{F}}_K^{LS}\mathbf{Q}\right)\left(\boldsymbol{\Lambda}_K^{LS}\mathbf{Q}\right)^{\top} = \tilde{\mathbf{F}}_K^{LS}\mathbf{Q}\mathbf{Q}^{\top}\left(\boldsymbol{\Lambda}_K^{LS}\right)^{\top} = \tilde{\mathbf{F}}_K^{LS}\left(\boldsymbol{\Lambda}_K^{LS}\right)^{\top}
  $$

  对任意正交矩阵 $\mathbf{Q}$ 都成立。
- 因此，要使因子符合标准 PCA 的归一化和排序要求，还需要加入一步旋转。

### 3.3 示例

![因子载荷误差和因子误差随迭代次数的变化](../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E6%8F%92%E5%9B%BE/L05/62e9fe-025-1.png)

![直接 PCA 与迭代法的数值结果](../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E6%8F%92%E5%9B%BE/L05/62e9fe-026-1.png)

**为什么？**

- 在某些情形下，ALS 更合适，甚至是必要的。
- 近年来，PCA 方法的发展带来了一些没有解析解的改进方法，因此需要采用 ALS 之类的迭代方法。一个值得注意的例子是 Kelly、Pruitt 和 Su（2019）提出的工具变量主成分分析（IPCA）方法：
  - 给定 $\boldsymbol{\Gamma}$ 的估计值，有 $\boldsymbol{f}_{t+1} = \left(\boldsymbol{\Gamma}^{\top}\mathbf{Z}_t^{\top}\mathbf{Z}_t\boldsymbol{\Gamma}\right)^{-1}\boldsymbol{\Gamma}^{\top}\mathbf{Z}_t^{\top}\boldsymbol{r}_{t+1}$。
  - 给定序列 $\{\boldsymbol{f}_t\}$（$t = 1,\cdots,T-1$）的估计值，有

    $$
    \operatorname{vec}(\boldsymbol{\Gamma}^{\top}) = \left(\sum_{t=1}^{T-1}\mathbf{Z}_t^{\top}\mathbf{Z}_t\otimes\boldsymbol{f}_{t+1}\boldsymbol{f}_{t+1}^{\top}\right)^{-1}\left(\sum_{t=1}^{T-1}\left[\mathbf{Z}_t\otimes\boldsymbol{f}_{t+1}^{\top}\right]^{\top}\boldsymbol{r}_{t+1}\right).
    $$

  其中，$\otimes$ 表示克罗内克积。

## 4. 样本协方差矩阵的三种表示

- 在潜在因子模型中，

  $$
  R_{i,t}=\boldsymbol{\beta}_i^{\top}\boldsymbol{f}_t+e_{i,t},
  $$

  收益率的共同变动由协方差结构概括。
- 当因子不可观测时，PCA 从收益率的样本协方差矩阵中提取潜在统计因子。
- 因此，样本协方差矩阵是传统 PCA 的核心实证对象。
- 同一个矩阵可以写成几种等价的形式，每种表示都突出了 PCA 的一个不同方面。

### 4.1 表示一：外积

- 设 $\mathbf{R}$ 为 $T\times N$ 的收益率矩阵，$\bar{\boldsymbol{R}}$ 为 $N\times 1$ 的样本均值向量，$\boldsymbol{R}_t$ 为时点 $t$ 的 $N\times 1$ 收益率向量。
- 样本协方差矩阵可以写成

  $$
  \mathbf{S}=\frac{1}{T}\sum_{t=1}^{T}(\boldsymbol{R}_t-\bar{\boldsymbol{R}})(\boldsymbol{R}_t-\bar{\boldsymbol{R}})^{\top}.
  $$

- 这是最直接的统计定义：每期用去均值后的收益率向量与自身做外积，再把各期的外积取平均，就得到样本协方差矩阵。

### 4.2 表示二：Gram 矩阵

- 定义去均值的收益率矩阵

  $$
  \tilde{\mathbf{R}}=\mathbf{R}-\mathbf{1}_T\bar{\boldsymbol{R}}^{\top},
  $$

  其中 $\mathbf{1}_T$ 是 $T\times 1$ 的全一向量。
- 于是，样本协方差矩阵可以写成

  $$
  \mathbf{S}=\frac{1}{T}\tilde{\mathbf{R}}^{\top}\tilde{\mathbf{R}}.
  $$

- 这种表示说明，$\mathbf{S}$ 是中心化收益率矩阵的 Gram 矩阵。这种形式最直接地将 PCA 与特征分解、奇异值分解（SVD）和低秩近似联系起来。

<span style="border:1px solid">传统 PCA 可以看作对矩阵 $\frac{1}{T}\tilde{\mathbf{R}}^{\top}\tilde{\mathbf{R}}$ 进行特征分解。</span>

### 4.3 表示三：二阶矩减去均值向量的外积

- 展开

  $$
  \tilde{\mathbf{R}}=\mathbf{R}-\mathbf{1}_T\bar{\boldsymbol{R}}^{\top}
  $$

  得到

  $$
  \mathbf{S}=\frac{1}{T}\mathbf{R}^{\top}\mathbf{R}-\bar{\boldsymbol{R}}\bar{\boldsymbol{R}}^{\top}.
  $$

- 这一分解将二阶矩项 $\frac{1}{T}\mathbf{R}^{\top}\mathbf{R}$ 与样本均值向量的外积 $\bar{\boldsymbol{R}}\bar{\boldsymbol{R}}^{\top}$ 分开。
- 这说明，传统 PCA 以二阶中心矩为基础，并不直接把平均收益率纳入估计目标。

**这三种形式为何重要**

| 表示 | 侧重点 | 意义 |
| --- | --- | --- |
| $\frac{1}{T}\sum_{t=1}^{T}(\boldsymbol{R}_t-\bar{\boldsymbol{R}})(\boldsymbol{R}_t-\bar{\boldsymbol{R}})^{\top}$ | 统计定义 | 说明样本协方差的含义 |
| $\frac{1}{T}\tilde{\mathbf{R}}^{\top}\tilde{\mathbf{R}}$ | Gram 矩阵／线性代数结构 | 将 PCA 与特征分解、SVD 和低秩近似联系起来 |
| $\frac{1}{T}\mathbf{R}^{\top}\mathbf{R}-\bar{\boldsymbol{R}}\bar{\boldsymbol{R}}^{\top}$ | 将二阶矩与一阶矩分开 | 为风险溢价 PCA（RP-PCA）和含经济目标的 PCA 等扩展方法提供思路 |

- 这三个公式在数学上等价，但它们提供了不同的视角，帮助理解传统 PCA 在做什么，以及后续方法在何处修改了所用的矩阵。

## 5. 奇异值分解与 $N \gg T$ 的情形

### 5.1 从协方差到奇异值分解

- 在传统的主成分分析（PCA）中，我们计算样本协方差矩阵的特征值和特征向量。

  $$
  \mathbf{S}=\frac{1}{T}\tilde{\mathbf{R}}^{\top}\tilde{\mathbf{R}}.
  $$
- 但这意味着，PCA 本质上是基于中心化收益率矩阵 $\tilde{\mathbf{R}}$ 本身的。
- 我们可以直接通过奇异值分解（SVD）分析 $\tilde{\mathbf{R}}$，而无需先构造 $\mathbf{S}$ 再将其对角化。
- 这样可以得到 PCA 的一种等价表示，计算起来通常更方便。
- 中心化收益率矩阵 $\tilde{\mathbf{R}}$ 可以写成如下奇异值分解：

  $$
  \tilde{\mathbf{R}}=\mathbf{U}\mathbf{D}\mathbf{V}^{\top},
  $$

  其中：
  - $\mathbf{U}$ 是一个 $T\times T$ 的正交矩阵，
  - $\mathbf{D}$ 是一个 $T\times N$ 的对角矩阵，对角元素为奇异值，
  - $\mathbf{V}$ 是一个 $N\times N$ 的正交矩阵。
- 若 $\tilde{\mathbf{R}}$ 的秩为 $q\leq\min(T,N)$，则非零奇异值为

  $$
  d_1\geq d_2\geq\cdots\geq d_q>0.
  $$
- 这一分解通过 $\mathbf{U}$ 揭示时间维度上的结构，同时通过 $\mathbf{V}$ 揭示横截面结构。

### 5.2 特征值之间的联系

- $\frac{1}{T}\tilde{\mathbf{R}}^{\top}\tilde{\mathbf{R}}$ 的特征值：

  $$
  \frac{1}{T}\tilde{\mathbf{R}}^{\top}\tilde{\mathbf{R}}=\mathbf{V}\left(\frac{\mathbf{D}^{\top}\mathbf{D}}{T}\right)\mathbf{V}^{\top}.
  $$

  因此，特征值为

  $$
  \lambda_i=\frac{d_i^2}{T}.
  $$
- $\frac{1}{N}\tilde{\mathbf{R}}\tilde{\mathbf{R}}^{\top}$ 的特征值：

  $$
  \frac{1}{N}\tilde{\mathbf{R}}\tilde{\mathbf{R}}^{\top}=\mathbf{U}\left(\frac{\mathbf{D}\mathbf{D}^{\top}}{N}\right)\mathbf{U}^{\top}.
  $$

  因此，特征值为

  $$
  \mu_i=\frac{d_i^2}{N}.
  $$
- $d_i=\sqrt{\lambda_i T}=\sqrt{\mu_i N}$

**特征向量之间的联系**

- 由 $\frac{1}{T}\tilde{\mathbf{R}}^{\top}\tilde{\mathbf{R}}=\mathbf{V}\left(\frac{\mathbf{D}^{\top}\mathbf{D}}{T}\right)\mathbf{V}^{\top}$ 容易看出，$\mathbf{V}$ 的各列 $\boldsymbol{v}_i$ 是 $\frac{1}{T}\tilde{\mathbf{R}}^{\top}\tilde{\mathbf{R}}$ 的特征向量。
- 类似地，由 $\frac{1}{N}\tilde{\mathbf{R}}\tilde{\mathbf{R}}^{\top}=\mathbf{U}\left(\frac{\mathbf{D}\mathbf{D}^{\top}}{N}\right)\mathbf{U}^{\top}$ 容易看出，$\mathbf{U}$ 的各列 $\boldsymbol{u}_i$ 是 $\frac{1}{N}\tilde{\mathbf{R}}\tilde{\mathbf{R}}^{\top}$ 的特征向量。
- 由于 $\tilde{\mathbf{R}}=\mathbf{U}\mathbf{D}\mathbf{V}^{\top}$ 且 $\tilde{\mathbf{R}}^{\top}=\mathbf{V}\mathbf{D}^{\top}\mathbf{U}^{\top}$，可得如下对称关系：

  $$
  \tilde{\mathbf{R}}\boldsymbol{v}_i=d_i\boldsymbol{u}_i,\qquad \tilde{\mathbf{R}}^{\top}\boldsymbol{u}_i=d_i\boldsymbol{v}_i.
  $$

  因此：

  $$
  \boldsymbol{u}_i=\frac{1}{d_i}\tilde{\mathbf{R}}\boldsymbol{v}_i,\qquad \boldsymbol{v}_i=\frac{1}{d_i}\tilde{\mathbf{R}}^{\top}\boldsymbol{u}_i.
  $$

### 5.3 用奇异值分解做主成分分析

- 右奇异向量 $\boldsymbol{v}_1,\cdots,\boldsymbol{v}_K$ 是前 $K$ 个主成分的载荷方向。
- 将它们组成矩阵

  $$
  \mathbf{V}_K=\begin{bmatrix}\boldsymbol{v}_1&\cdots&\boldsymbol{v}_K\end{bmatrix},
  $$

  则估计的因子矩阵为

  $$
  \hat{\mathbf{F}}_K=\tilde{\mathbf{R}}\mathbf{V}_K=\mathbf{U}_K\mathbf{D}_K.
  $$
- 因此：
  - PCA 因子载荷由右奇异向量给出。
  - 将数据投影到载荷方向上即可得到 PCA 因子的取值，也可以由 $\mathbf{U}_K\mathbf{D}_K$ 给出。
  - PCA 的特征值满足

    $$
    \hat{\lambda}_k=\frac{d_k^2}{T}.
    $$

**为什么奇异值分解在 $N \gg T$ 时有用**

- 在许多实证应用中，资产数量远大于样本长度，即 $N\gg T$。
- 在这种情况下，$N\times N$ 的协方差矩阵

  $$
  \mathbf{S}=\frac{1}{T}\tilde{\mathbf{R}}^{\top}\tilde{\mathbf{R}}
  $$

  的规模可能很大，而去均值后，它的秩至多为 $T-1$。
- 因此，使用规模较小的矩阵

  $$
  \frac{1}{N}\tilde{\mathbf{R}}\tilde{\mathbf{R}}^{\top}
  $$

  或直接计算 $\tilde{\mathbf{R}}$ 的奇异值分解，通常效率更高。
- 得到左奇异向量和奇异值后，可以用 $\boldsymbol{v}_i=\frac{1}{d_i}\tilde{\mathbf{R}}^{\top}\boldsymbol{u}_i$ 恢复右奇异向量和主成分载荷。

## 6. 风险溢价主成分分析

### 6.1 动机

- 传统主成分分析（PCA）从样本协方差矩阵中提取潜在因子，因此侧重于收益率的共同变动。
- 但在资产定价中，我们也关注一阶矩信息，因为预期收益率和风险溢价是核心研究对象。
- 这自然引出一个问题：能否调整因子提取问题，使 PCA 也能反映定价信息？

**最小二乘视角**

- 对协方差矩阵 $\mathbf{S}=\frac{1}{T}\tilde{\mathbf{R}}^\top\tilde{\mathbf{R}}=\frac{1}{T}\mathbf{R}^\top\mathbf{R}-\bar{\mathbf{R}}\bar{\mathbf{R}}^\top$ 做 PCA，等价于求解以下最小二乘问题。

  $$
  \min_{\boldsymbol{\Lambda},\tilde{\mathbf{F}}}\frac{1}{NT}\sum_{n=1}^{N}\sum_{t=1}^{T}\left(\tilde{R}_{t,n}-\tilde{\mathbf{F}}_t^\top\boldsymbol{\Lambda}_n\right)^2\qquad\text{其中 }\tilde{\mathbf{F}}=\tilde{\mathbf{R}}\boldsymbol{\Lambda}(\boldsymbol{\Lambda}^\top\boldsymbol{\Lambda})^{-1},
  $$

  其中，$\tilde{\mathbf{F}}_t^\top$ 是 $\tilde{\mathbf{F}}$ 的第 $t$ 行（因此 $\tilde{\mathbf{F}}_t^\top$ 是一个 $1\times K$ 的行向量），而 $\boldsymbol{\Lambda}_n^\top$ 是 $\boldsymbol{\Lambda}$ 的第 $n$ 行（因此 $\boldsymbol{\Lambda}_n^\top$ 是一个 $1\times K$ 的行向量）。
- 写成矩阵形式如下。

  $$
  \min_{\boldsymbol{\Lambda},\tilde{\mathbf{F}}}\frac{1}{NT}\left\|\tilde{\mathbf{R}}-\tilde{\mathbf{F}}\boldsymbol{\Lambda}^\top\right\|_F^2.
  $$

- 在约束 $\tilde{\mathbf{F}}=\tilde{\mathbf{R}}\boldsymbol{\Lambda}(\boldsymbol{\Lambda}^\top\boldsymbol{\Lambda})^{-1}$ 下，可以写成

  $$
  \tilde{\mathbf{R}}-\tilde{\mathbf{F}}\boldsymbol{\Lambda}^\top=\tilde{\mathbf{R}}-\tilde{\mathbf{R}}\boldsymbol{\Lambda}(\boldsymbol{\Lambda}^\top\boldsymbol{\Lambda})^{-1}\boldsymbol{\Lambda}^\top.
  $$
- 正交补投影矩阵为

  $$
  \mathbf{M}=\mathbf{I}_N-\boldsymbol{\Lambda}(\boldsymbol{\Lambda}^\top\boldsymbol{\Lambda})^{-1}\boldsymbol{\Lambda}^\top.
  $$
- 于是得到

  $$
  \min_{\boldsymbol{\Lambda},\tilde{\mathbf{F}}}\frac{1}{NT}\left\|\tilde{\mathbf{R}}\mathbf{M}\right\|_F^2.
  $$

**一个有用的视角**

- 取迹运算 $\operatorname{tr}()$ 满足 $\|\mathbf{A}\|_F^2=\operatorname{tr}(\mathbf{A}^\top\mathbf{A})=\operatorname{tr}(\mathbf{A}\mathbf{A}^\top)$。
- 因此有

  $$
  \frac{1}{NT}\left\|\tilde{\mathbf{R}}\mathbf{M}\right\|_F^2=\frac{1}{NT}\operatorname{tr}\left[(\tilde{\mathbf{R}}\mathbf{M})^\top(\tilde{\mathbf{R}}\mathbf{M})\right]=\frac{1}{NT}\operatorname{tr}\left[\mathbf{M}\tilde{\mathbf{R}}^\top\tilde{\mathbf{R}}\mathbf{M}\right].
  $$
- 可以从右向左理解这个等式。最小化 $\frac{1}{NT}\operatorname{tr}\left[\mathbf{M}\tilde{\mathbf{R}}^\top\tilde{\mathbf{R}}\mathbf{M}\right]$ 等价于最小化 $\frac{1}{NT}\|\tilde{\mathbf{R}}\mathbf{M}\|_F^2$。而 $\frac{1}{NT}\|\tilde{\mathbf{R}}\mathbf{M}\|_F^2$ 就是原目标函数的矩阵形式，优化原目标函数等价于对样本协方差矩阵 $\mathbf{S}=\frac{1}{T}\tilde{\mathbf{R}}^\top\tilde{\mathbf{R}}$ 做 PCA。

<span style="border:1px solid;padding:0.25em 0.5em">$\frac{1}{NT}\operatorname{tr}\left[\mathbf{M}\tilde{\mathbf{R}}^\top\tilde{\mathbf{R}}\mathbf{M}\right]$ 中间的矩阵 $\tilde{\mathbf{R}}^\top\tilde{\mathbf{R}}$ 就是将 $\mathbf{S}$ 按比例缩放后得到的矩阵。</span>

**推广这一思路**

- 传统的潜在因子研究对 $\mathbf{S}=\frac{1}{T}\tilde{\mathbf{R}}^\top\tilde{\mathbf{R}}$ 做 PCA，等价于求解

  $$
  \min_{\boldsymbol{\Lambda},\tilde{\mathbf{F}}}\frac{1}{NT}\left\|\tilde{\mathbf{R}}-\tilde{\mathbf{F}}\boldsymbol{\Lambda}^\top\right\|_F^2.
  $$
- 不过，上述等价关系表明，我们可以**调整优化问题的目标函数**。利用迹的性质，将调整后的目标写成最小化 $\frac{1}{NT}\operatorname{tr}[\mathbf{M}\mathbf{A}\mathbf{M}]$ 的形式，求解这个问题就等价于对 $\mathbf{A}$（或其按比例缩放后的矩阵，例如 $\frac{1}{T}\mathbf{A}$）做 PCA。

### 6.2 RP-PCA 的目标函数

- 为纳入定价信息，考虑以下目标函数。

  $$
  \min_{\boldsymbol{\Lambda},\mathbf{F}}\frac{1}{NT}\sum_{n=1}^{N}\sum_{t=1}^{T}\left(R_{t,n}-\mathbf{F}_t^\top\boldsymbol{\Lambda}_n\right)^2+\frac{\gamma}{N}\sum_{n=1}^{N}\left(\bar{R}_n-\boldsymbol{\Lambda}_n^\top\bar{\mathbf{F}}\right)^2
  $$

  约束条件为

  $$
  \mathbf{F}=\mathbf{R}\boldsymbol{\Lambda}(\boldsymbol{\Lambda}^\top\boldsymbol{\Lambda})^{-1}.
  $$
- 第一项衡量时间序列的拟合程度，第二项惩罚横截面定价误差。
- 系数 $\gamma$ 决定两项的相对权重。
- 将目标函数改写为矩阵形式。

  $$
  \frac{1}{NT}\left\|\mathbf{R}-\mathbf{F}\boldsymbol{\Lambda}^\top\right\|_F^2+\frac{\gamma}{N}\left\|\bar{\mathbf{R}}-\boldsymbol{\Lambda}\bar{\mathbf{F}}\right\|_F^2.
  $$
- 利用迹的性质，可将目标函数写成

  $$
  \frac{1}{NT}\operatorname{tr}\left[\mathbf{M}\left(\mathbf{R}^\top\mathbf{R}+\gamma T\bar{\mathbf{R}}\bar{\mathbf{R}}^\top\right)\mathbf{M}\right].
  $$

**来推导一下。**

**与 PCA 的联系**

$$
\frac{1}{NT}\operatorname{tr}\left[\mathbf{M}\left(\mathbf{R}^\top\mathbf{R}+\gamma T\bar{\mathbf{R}}\bar{\mathbf{R}}^\top\right)\mathbf{M}\right].
$$

- 可以直接看出，中间的矩阵是 $\mathbf{R}^\top\mathbf{R}+\gamma T\bar{\mathbf{R}}\bar{\mathbf{R}}^\top$，求解新的优化问题等价于对下列矩阵做特征分解。

  $$
  \boldsymbol{\Sigma}_{\mathrm{RP}}=\frac{1}{T}\left[\mathbf{R}^\top\mathbf{R}+\gamma T\bar{\mathbf{R}}\bar{\mathbf{R}}^\top\right]=\frac{1}{T}\mathbf{R}^\top\mathbf{R}+\gamma\bar{\mathbf{R}}\bar{\mathbf{R}}^\top.
  $$
- 由于目标函数同时考虑了资产收益率的时间序列信息和横截面信息，这种方法称为**风险溢价主成分分析**（RP-PCA）。
- 当 $\gamma=-1$ 时，$\boldsymbol{\Sigma}_{\mathrm{RP}}$ 化为样本协方差矩阵，RP-PCA 与传统 PCA 一致。

## 7. 含经济目标的主成分分析与 IPCA

**共同思路**

- 传统主成分分析（PCA）仅从收益率的共同波动中提取潜在因子。
- 接着要问的是，能否利用公司特征中的经济信息来估计潜在因子。
- 含经济目标的 PCA 与 IPCA 都采用了这一思路。
- 两者的共同思路是利用公司特征信息约束潜在因子的结构，通常借助特征管理组合实现。

### 7.1 含经济目标的 PCA

- Bryzgalova 等（2023）提出了一个通用的 PCA 框架，使研究者能够在因子提取中纳入经济目标。
- 假设我们构建 $L$ 个按特征排序的投资组合。令 $\mathbf{W}^{XS}$ 表示 $N \times L$ 的投资组合权重矩阵，并将相应的投资组合收益率定义为

  $$
  \mathbf{R}^{XS}=\mathbf{R}\mathbf{W}^{XS},
  $$

  其中 $\mathbf{R}^{XS}$ 是一个 $T \times L$ 矩阵。
- 由于每个特征管理组合都是股票的线性组合，用同一组权重加总个股的因子暴露，就得到组合的因子暴露：

  $$
  \boldsymbol{\Lambda}^{XS}=(\mathbf{W}^{XS})^\top\boldsymbol{\Lambda}.
  $$

- 这里的思路是估计潜在因子，使其同时拟合个股和特征管理组合的收益率。
- 由此得到以下目标函数：

  $$
  \min_{\boldsymbol{\Lambda},\mathbf{F}}\frac{1}{NT}\sum_{n=1}^{N}\sum_{t=1}^{T}\left(R_{t,n}-\mathbf{F}_t^\top\boldsymbol{\Lambda}_n\right)^2+\frac{\gamma}{LT}\sum_{l=1}^{L}\sum_{t=1}^{T}\left(R_{t,l}^{XS}-\mathbf{F}_t^\top\boldsymbol{\Lambda}_l^{XS}\right)^2.
  $$
- 第一项是通常的 PCA 重构误差。第二项要求潜在因子也能解释这些组合的收益率。
- 参数 $\gamma$ 控制这些经济目标对因子提取的影响程度。
- 第二项可以写成如下矩阵形式：

  $$
  \frac{\gamma}{LT}\left\|\mathbf{R}\mathbf{W}^{XS}-\mathbf{F}\boldsymbol{\Lambda}^\top\mathbf{W}^{XS}\right\|_F^2.
  $$
- 如果这 $L$ 个特征管理组合包含冗余信息，可以用以下投影矩阵表示它们所张成的空间：

  $$
  \mathbf{P}=\mathbf{W}^{XS}\left((\mathbf{W}^{XS})^\top\mathbf{W}^{XS}\right)^{-1}(\mathbf{W}^{XS})^\top.
  $$
- 此时，经济目标项变为

  $$
  \frac{\gamma}{LT}\left\|\mathbf{R}\mathbf{P}-\mathbf{F}\boldsymbol{\Lambda}^\top\mathbf{P}\right\|_F^2.
  $$
- 因此，相比传统 PCA，这种方法更侧重于拟合收益率在这些组合张成的空间中的分量。

### 7.2 IPCA 条件因子模型

- IPCA（Kelly、Pruitt 和 Su，2019）采用了另一种做法，使各期的因子载荷取决于当期的公司特征。
- 收益率模型为 $\boldsymbol{R}_{t+1}=\boldsymbol{\Lambda}_t\boldsymbol{f}_{t+1}+\boldsymbol{e}_{t+1}$，其中条件因子载荷设定为

  $$
  \underbrace{\boldsymbol{\Lambda}_t}_{N\times K}=\underbrace{\mathbf{Z}_t}_{N\times L}\underbrace{\boldsymbol{\Gamma}}_{L\times K},
  $$

  其中 $\mathbf{Z}_t$ 是 $t$ 时点的 $N \times L$ 公司特征矩阵。
- 将其代入因子模型可得

  $$
  \boldsymbol{R}_{t+1}=\mathbf{Z}_t\boldsymbol{\Gamma}\boldsymbol{f}_{t+1}+\boldsymbol{e}_{t+1}.
  $$
- 相应的估计问题为

  $$
  \min_{\boldsymbol{\Gamma},\mathbf{F}}\sum_{t=1}^{T-1}\left(\boldsymbol{R}_{t+1}-\mathbf{Z}_t\boldsymbol{\Gamma}\boldsymbol{f}_{t+1}\right)^\top\left(\boldsymbol{R}_{t+1}-\mathbf{Z}_t\boldsymbol{\Gamma}\boldsymbol{f}_{t+1}\right).
  $$

- IPCA 也可以从特征管理组合的角度来解释。
- 大致来说，每期都可以按每个特征构建一个组合，并计算组合收益率。
- 把这些组合的收益率按时间堆叠，就得到一个 $T \times L$ 的特征相关收益率面板。
- 随后，IPCA 从这个由特征驱动的收益率空间中提取少数几个潜在因子。

<span style="display:inline-block;border:1px solid">直观上，IPCA 因子近似于“由特征管理组合构成的组合”，而因子载荷是条件性的，因为它们由随时间变化的特征 $\mathbf{Z}_t$ 决定。</span>

**共同点与区别**

| | **含经济目标的 PCA** | **IPCA** |
| --- | --- | --- |
| 特征如何纳入 | 将特征管理组合纳入目标函数，作为经济目标 | 通过因子载荷结构 $\boldsymbol{\Lambda}_t=\mathbf{Z}_t\boldsymbol{\Gamma}$ 纳入 |
| 因子模型的性质 | 本质上仍是静态潜在因子提取问题 | 明确采用条件因子模型 |
| 特征管理组合的作用 | 直接引导因子估计侧重于与特征相关的收益率空间 | 为提取出的因子提供直观解释 |

- 共同点是，两者都利用公司特征来指导潜在因子的估计。
- 关键区别在于，IPCA 采用条件因子模型，而含经济目标的 PCA 主要是在静态的 PCA 式框架内修改估计目标。

## 8. 从潜在因子到选股

- 在大多数实证应用中，估计潜在因子并非最终目标。
- 投资者最终需要的是**个股层面的信号**，以便对单个资产进行排序、筛选或赋予权重。
- 为此还需多做一步，将估计得到的因子结构转化为预期收益率或与投资组合相关的敞口。
- 有两种自然的做法。
  - 使用因子隐含的预期收益率。
  - 使用个股对由潜在因子构成的有效组合的敞口。

### 8.1 方法一：因子隐含的预期收益率

- 用潜在因子选股的一种直接做法，是将其转化为对个股预期收益率的预测。
- 在因子模型下，
  $$
  \mathbb{E}_t[R_{i,t+1}]=\beta_{i,t}^{\top}\mathbb{E}_t[\boldsymbol{f}_{t+1}],
  $$
  因此，一个自然的排序信号是
  $$
  \hat{\mu}_{i,t+1}=\hat{\beta}_{i,t}^{\top}\hat{\boldsymbol{\mu}}_{f,t},
  $$
  其中，$\hat{\boldsymbol{\mu}}_{f,t}$ 是对因子风险溢价的预测。
- 随后，可以给因子隐含预期收益率较高的股票更高的权重，或将这些股票选入多空组合。
- 选股信号取决于因子敞口是固定的还是随时间变化的。
- **静态模型**
  $$
  \hat{\mu}_{i,t+1}=\hat{\beta}_i^{\top}\hat{\boldsymbol{\mu}}_{f,t}.
  $$
  在这里，横截面差异主要来自固定的因子载荷，通常用较长窗口内的数据或历史均值估计因子风险溢价。
- **动态模型**
  $$
  \hat{\mu}_{i,t+1}=\hat{\beta}_{i,t}^{\top}\hat{\boldsymbol{\mu}}_{f,t}.
  $$
  此时，当期的公司特征或状态变量会改变因子敞口，从而影响排序。
- 因此，静态模型给出的排序相对稳定，而动态模型给出的选股信号取决于当前条件，并随时间变化。

### 8.2 方法二：由潜在因子构成的定价组合

- 第二种做法是将潜在因子空间压缩为一个定价组合。
- 设潜在因子的均值为 $\boldsymbol{\mu}_f$，协方差矩阵为 $\boldsymbol{\Sigma}_f$。因子空间中的均值－方差有效组合满足
  $$
  \boldsymbol{w}_f^{\star}\propto\boldsymbol{\Sigma}_f^{-1}\boldsymbol{\mu}_f.
  $$
- 由此可定义由潜在因子构成的有效组合的收益率
  $$
  R_t^{\star}=(\boldsymbol{w}_f^{\star})^{\top}\boldsymbol{f}_t.
  $$
- 这样，选股问题就简化为衡量每只股票对这一定价组合的敞口。
- 构建该组合后，可以把它的收益率 $R_t^{\star}$ 作为解释变量，逐只股票做收益率回归。
  $$
  R_{i,t}=\alpha_i+\beta_i^{\star}R_t^{\star}+e_{i,t}.
  $$
- 这种形式与资本资产定价模型（CAPM）类似，其中的市场组合由估计得到的潜在因子所张成的定价组合替代。
- 估计得到的系数 $\beta_i^{\star}$ 概括了股票 $i$ 对该有效组合的敞口。
- 随后，可以按 $\beta_i^{\star}$ 对股票排序，得到基于潜在因子结构的单指数选股规则。

**两种方法的联系**

- 这两种选股规则密切相关。
- 在潜在因子模型下，
  $$
  R_{i,t}=\beta_i^{\top}\boldsymbol{f}_t+e_{i,t},
  $$
  且有
  $$
  \boldsymbol{w}_f^{\star}\propto\boldsymbol{\Sigma}_f^{-1}\boldsymbol{\mu}_f,
  $$
  因此得到
  $$
  \begin{aligned}
  \operatorname{Cov}(R_{i,t},R_t^{\star})
    &=\operatorname{Cov}\left(\beta_i^{\top}\boldsymbol{f}_t+e_{i,t},(\boldsymbol{w}_f^{\star})^{\top}\boldsymbol{f}_t\right)\\
    &=\operatorname{Cov}\left(\beta_i^{\top}\boldsymbol{f}_t,(\boldsymbol{w}_f^{\star})^{\top}\boldsymbol{f}_t\right)\\
    &=\beta_i^{\top}\boldsymbol{\Sigma}_f\boldsymbol{w}_f^{\star}\propto\beta_i^{\top}\boldsymbol{\mu}_f.
  \end{aligned}
  $$
- 因此，按个股对该有效组合的 beta 排序，是对因子隐含的预期收益率信号做一维投影。

## 9. 要点与展望

### 9.1 本讲要点

- 我们从经典因子模型及其隐含的协方差结构讲起。
- 随后，我们考察了构建因子的两条主要路径：
  - 依据经济直觉构建投资组合，得到可观测因子。
  - 用统计方法从收益率的共同变动中提取潜在因子。
- 提取潜在因子的基准方法是主成分分析（PCA）。风险溢价主成分分析（RP-PCA）、含经济目标的主成分分析和工具变量主成分分析（IPCA）展示了如何将经济信息纳入因子估计。

**对 $\beta$ 建模：一种新常态**

- 再次考虑条件潜在因子模型：

  $$
  R_{i,t+1}=\beta(\mathbf{C})_{i,t}^{\top}\boldsymbol{f}_{t+1}+e_{i,t+1},
  $$

  其中，$\mathbf{C}$ 表示与资产收益率相关的公司特征。在这一框架下，建模工作集中在因子暴露 $\beta$ 上。
- $\beta()$ 将一个庞大的信息集映射到一个小型因子模型（$\mathbb{R}^{L}\to\mathbb{R}^{K},\ L\gg K$）。一旦求得 $\beta()$，也就求得了因子收益率，即 $\boldsymbol{f}_{t+1}=(\beta_t^{\top}\beta_t)^{-1}\beta_t^{\top}\boldsymbol{R}_{t+1}$。
- 在这一框架下，可以将 IPCA 模型理解为通过 $\boldsymbol{\Gamma}$ 将公司特征线性映射到 $\beta$。更一般地，可以允许 $\beta(\cdot)$ 为非线性函数，从而可以在资产定价中使用机器学习方法。

### 9.2 展望

- 将 $\beta$ 视为公司特征的可估计函数后，就可以在一个更统一的框架下研究因子模型方法和随机贴现因子（SDF）方法。
- 这为正则化、模型选择和机器学习方法提供了应用空间，同时也带来了新的计量经济学问题。
- 尤其是，随着研究者检验更多特征、因子和模型，控制错误发现变得越来越重要。
- 下一讲将讨论这一问题，即实证金融中的多重假设检验。

<span style="display:inline-block;width:100%;text-align:center">*有问题吗？*</span>

*© 2024–2026 Chuan Shi · 香港中文大学（深圳）数据科学学院 · [英文课件](../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E5%8E%9F%E4%BB%B6/%E8%AF%BE%E4%BB%B6/STA4020_L5_Expected%20Return%20Modeling%20III.pdf)*
