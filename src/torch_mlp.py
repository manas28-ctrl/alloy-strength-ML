"""
A small neural network (multilayer perceptron) written in PyTorch.

It follows the same pattern as the class notebooks (lec24 and lec25):
  * a model class that holds W1, b1, W2, b2 as tensors with requires_grad=True
  * a forward pass: hidden = tanh(W1 x + b1), output = W2 hidden + b2
  * a training loop that picks a random minibatch, computes the mean squared
    error, calls .backward() to get gradients with autograd, and then takes a
    gradient descent step inside torch.no_grad()

Two small differences from the notebooks:
  * the forward pass handles a whole minibatch at once (a matrix of inputs)
    instead of one sample at a time, which gives the same numbers but runs
    much faster
  * `TorchMLPRegressor` wraps the model with fit() and predict() so that
    scikit-learn can cross-validate it and measure permutation importance
"""
import numpy as np
import torch
from sklearn.base import BaseEstimator, RegressorMixin

torch.set_num_threads(1)  # the network is tiny, so one thread is fastest


class MLP_modelClass:
    def __init__(self, input_dim, hidden_dim, output_dim):
        # Layer 1: input -> hidden.  Layer 2: hidden -> output.
        # Starting weights are random numbers, scaled down so tanh does not
        # saturate at the start of training.
        self.W1 = (torch.randn(hidden_dim, input_dim) / input_dim**0.5).requires_grad_()
        self.b1 = torch.zeros(hidden_dim, requires_grad=True)
        self.W2 = (torch.randn(output_dim, hidden_dim) / hidden_dim**0.5).requires_grad_()
        self.b2 = torch.zeros(output_dim, requires_grad=True)

    def parameters(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def forward(self, x):
        # x has one row per sample and one column per input.
        h1 = torch.tanh(x @ self.W1.T + self.b1)  # hidden layer
        return h1 @ self.W2.T + self.b2  # output layer, no activation


class TorchMLPRegressor(BaseEstimator, RegressorMixin):
    """Trains MLP_modelClass with minibatch gradient descent."""

    def __init__(self, hidden_dim=64, learning_rate=0.05, num_steps=15000,
                 batch_size=32, seed=42):
        self.hidden_dim = hidden_dim
        self.learning_rate = learning_rate
        self.num_steps = num_steps
        self.batch_size = batch_size
        self.seed = seed

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)

        # Standardize inputs and target: subtract the mean, divide by the std.
        self.x_mean_, self.x_std_ = X.mean(axis=0), X.std(axis=0)
        self.y_mean_, self.y_std_ = y.mean(), y.std()
        X_t = torch.tensor((X - self.x_mean_) / self.x_std_, dtype=torch.float32)
        y_t = torch.tensor((y - self.y_mean_) / self.y_std_, dtype=torch.float32)

        torch.manual_seed(self.seed)
        self.model_ = MLP_modelClass(X.shape[1], self.hidden_dim, 1)
        self.loss_history_ = []

        for step in range(self.num_steps):
            # Zero out the gradients from the previous step.
            for p in self.model_.parameters():
                if p.grad is not None:
                    p.grad.zero_()

            # Randomly select a minibatch.
            idx = torch.randint(0, len(X_t), (self.batch_size,))
            y_pred = self.model_.forward(X_t[idx])
            loss = ((y_pred - y_t[idx]) ** 2).mean()  # mean squared error

            # Take the gradient with autograd.
            loss.backward()

            # Gradient descent step. The step size shrinks steadily to zero,
            # which calms the noise from using random minibatches near the end.
            lr = self.learning_rate * (1 - step / self.num_steps)
            with torch.no_grad():
                for p in self.model_.parameters():
                    p -= lr * p.grad

            if step % 100 == 0:
                self.loss_history_.append(loss.item())
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        X_t = torch.tensor((X - self.x_mean_) / self.x_std_, dtype=torch.float32)
        with torch.no_grad():
            out = self.model_.forward(X_t).numpy().ravel()
        return out * self.y_std_ + self.y_mean_
