from builtins import range
import numpy as np
from random import shuffle
from past.builtins import xrange


def softmax_loss_naive(W, X, y, reg):
    """
    Softmax loss function, naive implementation (with loops)

    Inputs have dimension D, there are C classes, and we operate on minibatches
    of N examples.

    Inputs:
    - W: A numpy array of shape (D, C) containing weights.
    - X: A numpy array of shape (N, D) containing a minibatch of data.
    - y: A numpy array of shape (N,) containing training labels; y[i] = c means
      that X[i] has label c, where 0 <= c < C.
    - reg: (float) regularization strength

    Returns a tuple of:
    - loss as single float
    - gradient with respect to weights W; an array of same shape as W
    """
    # Initialize the loss and gradient to zero.
    loss = 0.0
    dW = np.zeros_like(W)

    # Compute the loss and the gradient
    num_classes = W.shape[1]
    num_train = X.shape[0]
    for i in range(num_train):
        scores = X[i].dot(W)  # Shape: (C,)
        
        # Subtract the maximum score for numerical stability
        scores -= np.max(scores)
        p = np.exp(scores)
        p /= p.sum()  # Normalize to get probabilities, shape: (C,)
        
        # Loss contribution: -log(probability of correct class)
        loss -= np.log(p[y[i]])
        
        # Gradient computation
        # For each class j, dL_i/dW[:, j] = (p[j] - 1{j == y[i]}) * X[i]
        for j in range(num_classes):
            indicator = 1 if j == y[i] else 0  # 1 if j is the correct class, 0 otherwise
            dW[:, j] += (p[j] - indicator) * X[i]  # Accumulate gradient contribution

    # Average the loss and gradient over the number of examples
    loss /= num_train
    dW /= num_train
    
    # Add regularization to loss and gradient
    loss += reg * np.sum(W * W)  # L2 regularization: reg * ||W||_F^2
    dW += 2 * reg * W  # Gradient of regularization: 2 * reg * W

    return loss, dW


def softmax_loss_vectorized(W, X, y, reg):
    """
    Softmax loss function, vectorized version.

    Inputs and outputs are the same as softmax_loss_naive.
    """
    # Initialize the loss and gradient to zero.
    loss = 0.0
    dW = np.zeros_like(W)

    num_train = X.shape[0]
    
    # Compute scores for all examples: X (N, D) dot W (D, C) -> (N, C)
    scores = X.dot(W)
    
    # Subtract maximum score per example for numerical stability
    scores -= np.max(scores, axis=1, keepdims=True)
    
    # Compute probabilities
    exp_scores = np.exp(scores)  # Shape: (N, C)
    p = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)  # Shape: (N, C)
    
    # Compute loss: -sum(log(p[y[i]])) / N + regularization
    correct_class_probs = p[np.arange(num_train), y]  # Probabilities of correct classes
    loss = -np.sum(np.log(correct_class_probs)) / num_train + reg * np.sum(W * W)
    
    # Compute gradient
    # dL/dscores = p - indicator, where indicator[i, y[i]] = 1, else 0
    d_scores = p.copy()  # Shape: (N, C)
    d_scores[np.arange(num_train), y] -= 1  # Subtract 1 from correct class probabilities
    d_scores /= num_train  # Average over N
    
    # Gradient w.r.t. W: X.T (D, N) dot d_scores (N, C) -> (D, C)
    dW = X.T.dot(d_scores) + 2 * reg * W  # Add regularization gradient

    return loss, dW