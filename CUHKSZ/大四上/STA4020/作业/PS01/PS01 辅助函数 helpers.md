~~~python
import numpy as np


def markowitz_weights(mean, covariance, target):
    """
    在以下约束下最小化投资组合方差：
        weights @ mean = target
        weights.sum() = 1

    允许卖空。

    参数
    ----
    mean : 类数组，形状为 (N,)
        以小数表示的预期简单收益率。
    covariance : 类数组，形状为 (N, N)
        收益率协方差矩阵。
    target : float
        同一频率下的目标预期收益率。

    返回值
    ------
    weights : ndarray，形状为 (N,)
    """
    mean = np.asarray(mean, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    ones = np.ones(len(mean))

    # 求解线性方程组，避免显式求逆。
    x = np.linalg.solve(covariance, mean)
    y = np.linalg.solve(covariance, ones)

    A = mean @ x
    B = mean @ y
    C = ones @ y

    lam, gamma = np.linalg.solve(
        np.array([[A, B], [B, C]]),
        np.array([target, 1.0]),
    )

    return lam * x + gamma * y
~~~

[helpers.py](../../%E9%85%8D%E5%A5%97%E8%B5%84%E6%96%99/%E5%8E%9F%E4%BB%B6/%E4%BD%9C%E4%B8%9A/PS1/helpers.py)
