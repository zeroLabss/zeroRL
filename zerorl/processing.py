"""Observation normalization utilities for RL training.

Provides NormMeanStd (running mean/std) and NormMinMax (min-max scaling)
for preprocessing observations before feeding them to the agent.
"""

import torch
from torch import nn
from torch import Tensor
from zerorl.compiler import fast_compile


class NormMeanStd(nn.Module):
    """Running mean/std normalizer using Welford's online algorithm.

    Tracks mean and variance incrementally as new data arrives.
    Call update() to feed new batches, then normalize() to normalize.
    """

    mean: Tensor
    var: Tensor
    count: float

    def __init__(self,
                 shape: tuple[int,...],
                 epsilon: float = 1e-4):
        """Initialize normalizer.

        Args:
            shape: Shape of a single observation.
            device: Torch device to allocate tensors on.
            epsilon: Initial count for numerical stability.
        """
        super().__init__()
        self.register_buffer("mean", torch.zeros(shape))
        self.register_buffer("var", torch.ones(shape))
        self.register_buffer("count", torch.tensor(epsilon))

    def update(self, x: Tensor):
        """Update running statistics with a new batch of observations.

        Args:
            x: Batch of observations, shape (batch_size, *shape).
        """
        x = x.to(self.mean.device)
        if x.dim() == 1: x = x.unsqueeze(0)
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, correction=0)
        batch_count = x.shape[0]

        delta = batch_mean - self.mean
        new_count = self.count + batch_count
        self.mean += delta * batch_count / new_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + torch.square(delta) * self.count * batch_count / new_count
        self.var = m2 / new_count
        self.count =  new_count


    # NOTE: intentionally NOT compile-decorated — compiling this one-line
    # elementwise op costs ~19s of dynamo/inductor time per shape on CPU
    # mode (CUDA hidden) while providing no speedup; it made try_agent and
    # the first training update look frozen.
    @fast_compile
    def normalize(self, x: Tensor) -> Tensor:
        """Normalize observations using current running statistics."""
        return (x - self.mean) / torch.sqrt(self.var + 1e-8)


    def state_dict(self) -> dict[str, Tensor]:
        """Return running statistics as a serializable dict."""
        return  {
                "mean": self.mean.clone(),
                "var": self.var.clone(),
                "count": torch.tensor(self.count, dtype=torch.float32)
                }


    def load_state_dict(self, state_dict: dict[str, Tensor]):
        """Restore running statistics from a dict."""
        self.mean  = state_dict["mean"].to(self.var.device)
        self.var = state_dict["var"].to(self.var.device)
        self.count = state_dict["count"].item()


class NormMinMax(nn.Module):
    """Min-max normalizer that scales observations to a fixed range."""
    def __init__(self, low: Tensor, high: Tensor):
        """Initialize normalizer.

        Args:
            low: Minimum values for each dimension.
            high: Maximum values for each dimension.
            device: Torch device to allocate tensors on.
        """
        self.register_buffer("low", low.clone())
        self.register_buffer("high", high.clone())
        self.register_buffer("scale", 1.0 / (high - low + 1e-8))

    @fast_compile
    def normalize(self, x: Tensor):
        """Normalize observations using min-max scaling."""
        return (x - self.low) * self.scale
