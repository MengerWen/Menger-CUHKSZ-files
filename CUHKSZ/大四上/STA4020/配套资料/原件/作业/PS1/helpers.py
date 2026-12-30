import numpy as np


def markowitz_weights(mean, covariance, target):
    """
    Minimize portfolio variance subject to:
        weights @ mean = target
        weights.sum() = 1

    Short selling is allowed.

    Parameters
    ----------
    mean : array-like, shape (N,)
        Expected simple returns, in decimal form.
    covariance : array-like, shape (N, N)
        Return covariance matrix.
    target : float
        Target expected return at the same frequency.

    Returns
    -------
    weights : ndarray, shape (N,)
    """
    mean = np.asarray(mean, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    ones = np.ones(len(mean))

    # Solve linear systems instead of forming an explicit inverse.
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
