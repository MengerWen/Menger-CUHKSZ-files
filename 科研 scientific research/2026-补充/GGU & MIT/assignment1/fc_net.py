from builtins import range
from builtins import object
import os
import numpy as np

from ..layers import *
from ..layer_utils import *

class TwoLayerNet(object):
    """
    A two-layer fully-connected neural network with ReLU nonlinearity and
    softmax loss that uses a modular layer design. We assume an input dimension
    of D, a hidden dimension of H, and perform classification over C classes.

    The architecture should be affine - relu - affine - softmax.

    Note that this class does not implement gradient descent; instead, it
    will interact with a separate Solver object that is responsible for running
    optimization.

    The learnable parameters of the model are stored in the dictionary
    self.params that maps parameter names to numpy arrays.
    """

    def __init__(
        self,
        input_dim=3 * 32 * 32,
        hidden_dim=100,
        num_classes=10,
        weight_scale=1e-3,
        reg=0.0,
    ):
        """
        Initialize a new network.

        Inputs:
        - input_dim: An integer giving the size of the input
        - hidden_dim: An integer giving the size of the hidden layer
        - num_classes: An integer giving the number of classes to classify
        - weight_scale: Scalar giving the standard deviation for random
          initialization of the weights.
        - reg: Scalar giving L2 regularization strength.
        """
        self.params = {}
        self.reg = reg

        # Initialize the weights and biases of the two-layer net
        # Weights are initialized from a Gaussian with mean 0 and std weight_scale
        # Biases are initialized to zero
        self.params['W1'] = weight_scale * np.random.randn(input_dim, hidden_dim)
        self.params['b1'] = np.zeros(hidden_dim)
        self.params['W2'] = weight_scale * np.random.randn(hidden_dim, num_classes)
        self.params['b2'] = np.zeros(num_classes)

    def loss(self, X, y=None):
        """
        Compute loss and gradient for a minibatch of data.

        Inputs:
        - X: Array of input data of shape (N, d_1, ..., d_k)
        - y: Array of labels, of shape (N,). y[i] gives the label for X[i].

        Returns:
        If y is None, then run a test-time forward pass of the model and return:
        - scores: Array of shape (N, C) giving classification scores, where
          scores[i, c] is the classification score for X[i] and class c.

        If y is not None, then run a training-time forward and backward pass and
        return a tuple of:
        - loss: Scalar value giving the loss
        - grads: Dictionary with the same keys as self.params, mapping parameter
          names to gradients of the loss with respect to those parameters.
        """
        scores = None
        # Extract parameters
        W1, b1 = self.params['W1'], self.params['b1']
        W2, b2 = self.params['W2'], self.params['b2']

        # Forward pass: affine - relu - affine
        out1, cache1 = affine_forward(X, W1, b1)
        out2, cache2 = relu_forward(out1)
        scores, cache3 = affine_forward(out2, W2, b2)

        # If in test mode, return scores
        if y is None:
            return scores

        loss, grads = 0, {}
        # Compute softmax loss
        loss, dscores = softmax_loss(scores, y)
        # Add L2 regularization (with factor 0.5 as specified)
        loss += 0.5 * self.reg * (np.sum(W1**2) + np.sum(W2**2))

        # Backward pass
        dout2, dW2, db2 = affine_backward(dscores, cache3)
        dout1 = relu_backward(dout2, cache2)
        dx, dW1, db1 = affine_backward(dout1, cache1)

        # Add regularization gradients
        dW1 += self.reg * W1
        dW2 += self.reg * W2

        # Store gradients in dictionary
        grads['W1'] = dW1
        grads['b1'] = db1
        grads['W2'] = dW2
        grads['b2'] = db2

        return loss, grads

    def save(self, fname):
        """Save model parameters."""
        fpath = os.path.join(os.path.dirname(__file__), "../saved/", fname)
        params = self.params
        np.save(fpath, params)
        print(fname, "saved.")
    
    def load(self, fname):
        """Load model parameters."""
        fpath = os.path.join(os.path.dirname(__file__), "../saved/", fname)
        if not os.path.exists(fpath):
            print(fname, "not available.")
            return False
        else:
            params = np.load(fpath, allow_pickle=True).item()
            self.params = params
            print(fname, "loaded.")
            return True

class FullyConnectedNet(object):
    """Class for a multi-layer fully connected neural network.

    Network contains an arbitrary number of hidden layers, ReLU nonlinearities,
    and a softmax loss function. This will also implement dropout and batch/layer
    normalization as options. For a network with L layers, the architecture will be

    {affine - [batch/layer norm] - relu - [dropout]} x (L - 1) - affine - softmax

    where batch/layer normalization and dropout are optional and the {...} block is
    repeated L - 1 times.

    Learnable parameters are stored in the self.params dictionary and will be learned
    using the Solver class.
    """

    def __init__(
        self,
        hidden_dims,
        input_dim=3 * 32 * 32,
        num_classes=10,
        dropout_keep_ratio=1,
        normalization=None,
        reg=0.0,
        weight_scale=1e-2,
        dtype=np.float32,
        seed=None,
    ):
        """Initialize a new FullyConnectedNet.

        Inputs:
        - hidden_dims: A list of integers giving the size of each hidden layer.
        - input_dim: An integer giving the size of the input.
        - num_classes: An integer giving the number of classes to classify.
        - dropout_keep_ratio: Scalar between 0 and 1 giving dropout strength.
            If dropout_keep_ratio=1 then the network should not use dropout at all.
        - normalization: What type of normalization the network should use. Valid values
            are "batchnorm", "layernorm", or None for no normalization (the default).
        - reg: Scalar giving L2 regularization strength.
        - weight_scale: Scalar giving the standard deviation for random
            initialization of the weights.
        - dtype: A numpy datatype object; all computations will be performed using
            this datatype. float32 is faster but less accurate, so you should use
            float64 for numeric gradient checking.
        - seed: If not None, then pass this random seed to the dropout layers.
        """
        self.normalization = normalization
        self.use_dropout = dropout_keep_ratio != 1
        self.reg = reg
        self.num_layers = 1 + len(hidden_dims)
        self.dtype = dtype
        self.params = {}

        # Define layer dimensions
        layer_dims = [input_dim] + hidden_dims + [num_classes]

        # Initialize weights and biases for all layers
        for i in range(1, self.num_layers + 1):
            self.params['W' + str(i)] = weight_scale * np.random.randn(layer_dims[i-1], layer_dims[i])
            self.params['b' + str(i)] = np.zeros(layer_dims[i])

        # Initialize normalization parameters (gamma and beta) for hidden layers
        if self.normalization in ['batchnorm', 'layernorm']:
            for i in range(1, self.num_layers):
                self.params['gamma' + str(i)] = np.ones(hidden_dims[i-1])
                self.params['beta' + str(i)] = np.zeros(hidden_dims[i-1])

        # Configure dropout parameters
        self.dropout_param = {}
        if self.use_dropout:
            self.dropout_param = {"mode": "train", "p": dropout_keep_ratio}
            if seed is not None:
                self.dropout_param["seed"] = seed

        # Configure normalization parameters
        self.bn_params = []
        if self.normalization == "batchnorm":
            self.bn_params = [{"mode": "train"} for _ in range(self.num_layers - 1)]
        if self.normalization == "layernorm":
            self.bn_params = [{} for _ in range(self.num_layers - 1)]

        # Cast all parameters to the correct datatype
        for k, v in self.params.items():
            self.params[k] = v.astype(dtype)

    def loss(self, X, y=None):
        """Compute loss and gradient for the fully connected net.
        
        Inputs:
        - X: Array of input data of shape (N, d_1, ..., d_k)
        - y: Array of labels, of shape (N,). y[i] gives the label for X[i].

        Returns:
        If y is None, then run a test-time forward pass of the model and return:
        - scores: Array of shape (N, C) giving classification scores, where
            scores[i, c] is the classification score for X[i] and class c.

        If y is not None, then run a training-time forward and backward pass and
        return a tuple of:
        - loss: Scalar value giving the loss
        - grads: Dictionary with the same keys as self.params, mapping parameter
            names to gradients of the loss with respect to those parameters.
        """
        X = X.astype(self.dtype)
        mode = "test" if y is None else "train"

        # Set train/test mode for batchnorm and dropout
        if self.use_dropout:
            self.dropout_param["mode"] = mode
        if self.normalization == "batchnorm":
            for bn_param in self.bn_params:
                bn_param["mode"] = mode

        scores = None
        out = X
        # Lists to store caches for backward pass
        cache_affine = []
        cache_norm = []
        cache_relu = []
        cache_dropout = []

        # Forward pass for hidden layers
        for i in range(1, self.num_layers):
            W = self.params['W' + str(i)]
            b = self.params['b' + str(i)]
            out, cache_a = affine_forward(out, W, b)
            cache_affine.append(cache_a)

            # Apply normalization if specified
            if self.normalization == 'batchnorm':
                gamma = self.params['gamma' + str(i)]
                beta = self.params['beta' + str(i)]
                out, cache_n = batchnorm_forward(out, gamma, beta, self.bn_params[i-1])
                cache_norm.append(cache_n)
            elif self.normalization == 'layernorm':
                gamma = self.params['gamma' + str(i)]
                beta = self.params['beta' + str(i)]
                out, cache_n = layernorm_forward(out, gamma, beta, self.bn_params[i-1])
                cache_norm.append(cache_n)
            else:
                cache_norm.append(None)

            # Apply ReLU
            out, cache_r = relu_forward(out)
            cache_relu.append(cache_r)

            # Apply dropout if specified
            if self.use_dropout:
                out, cache_d = dropout_forward(out, self.dropout_param)
                cache_dropout.append(cache_d)
            else:
                cache_dropout.append(None)

        # Output layer (affine only)
        W_last = self.params['W' + str(self.num_layers)]
        b_last = self.params['b' + str(self.num_layers)]
        scores, cache_affine_last = affine_forward(out, W_last, b_last)

        # If in test mode, return scores
        if mode == "test":
            return scores

        loss, grads = 0.0, {}
        # Compute softmax loss
        loss, dscores = softmax_loss(scores, y)
        # Add L2 regularization for weights only
        reg_sum = sum(np.sum(self.params['W' + str(i)]**2) for i in range(1, self.num_layers + 1))
        loss += 0.5 * self.reg * reg_sum

        # Backward pass
        # Output layer
        dout, dW_last, db_last = affine_backward(dscores, cache_affine_last)
        grads['W' + str(self.num_layers)] = dW_last + self.reg * W_last
        grads['b' + str(self.num_layers)] = db_last

        # Backward pass through hidden layers
        for i in range(self.num_layers - 1, 0, -1):
            if self.use_dropout:
                dout = dropout_backward(dout, cache_dropout[i-1])
            dout = relu_backward(dout, cache_relu[i-1])
            if self.normalization == 'batchnorm':
                dout, dgamma, dbeta = batchnorm_backward(dout, cache_norm[i-1])
                grads['gamma' + str(i)] = dgamma
                grads['beta' + str(i)] = dbeta
            elif self.normalization == 'layernorm':
                dout, dgamma, dbeta = layernorm_backward(dout, cache_norm[i-1])
                grads['gamma' + str(i)] = dgamma
                grads['beta' + str(i)] = dbeta
            dout, dW, db = affine_backward(dout, cache_affine[i-1])
            W = self.params['W' + str(i)]
            grads['W' + str(i)] = dW + self.reg * W
            grads['b' + str(i)] = db

        return loss, grads

    def save(self, fname):
        """Save model parameters."""
        fpath = os.path.join(os.path.dirname(__file__), "../saved/", fname)
        params = self.params
        np.save(fpath, params)
        print(fname, "saved.")
    
    def load(self, fname):
        """Load model parameters."""
        fpath = os.path.join(os.path.dirname(__file__), "../saved/", fname)
        if not os.path.exists(fpath):
            print(fname, "not available.")
            return False
        else:
            params = np.load(fpath, allow_pickle=True).item()
            self.params = params
            print(fname, "loaded.")
            return True