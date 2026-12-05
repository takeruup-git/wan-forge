import math
import torch
from torch import nn
from torch.nn import functional as F


class Projection(nn.Module):
    def __init__(self, n, d, activation):
        super().__init__()
        self.linear_1 = nn.Linear(n, d)
        self.linear_2 = nn.Linear(d, d)
        self.activation = activation

    def forward(self, x):
        return self.linear_2(self.activation(self.linear_1(x)))


class Conditioning(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.freq_dim = c.freq_dim
        self.time_embedder = Projection(c.freq_dim, c.inner_dim, nn.SiLU())
        self.time_proj = nn.Linear(c.inner_dim, 6 * c.inner_dim)
        self.text_embedder = Projection(c.text_dim, c.inner_dim, nn.GELU(approximate="tanh"))

    def time(self, t, dtype):
        half = self.freq_dim // 2
        freq = (-math.log(10000) * torch.arange(half, device=t.device).float() / half).exp()
        angle = t.float()[:, None] * freq
        inputs = torch.cat((angle.cos(), angle.sin()), -1)
        emb = self.time_embedder(inputs.to(self.time_embedder.linear_1.weight.dtype)).to(dtype)
        return emb, self.time_proj(F.silu(emb)).unflatten(-1, (6, -1))
