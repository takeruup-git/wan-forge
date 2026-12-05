import torch
from torch import nn
from .attention import Attention
from .norms import FP32LayerNorm


from .kernels.triton_ops import triton_layernorm_adaln, triton_gated_residual_add


class FeedForward(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.fc1 = nn.Linear(c.inner_dim, c.ffn_dim)
        self.fc2 = nn.Linear(c.ffn_dim, c.inner_dim)

    def forward(self, x):
        return self.fc2(torch.nn.functional.gelu(self.fc1(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c.inner_dim
        self.scale_shift_table = nn.Parameter(torch.randn(1, 6, d) / d**0.5)
        self.norm1 = FP32LayerNorm(d, c.eps, elementwise_affine=False)
        self.norm2 = FP32LayerNorm(d, c.eps)
        self.norm3 = FP32LayerNorm(d, c.eps, elementwise_affine=False)
        self.attn1 = Attention(c)
        self.attn2 = Attention(c)
        self.ffn = FeedForward(c)

    def adaln(self, norm, x, scale, shift):
        if getattr(self, "use_triton", False) and x.is_cuda:
            return triton_layernorm_adaln(x, scale, shift, norm.eps)
        return (norm(x.float()) * (1 + scale) + shift).to(x.dtype)

    def residual(self, x, y, gate):
        if getattr(self, "use_triton", False) and x.is_cuda:
            return triton_gated_residual_add(x, y, gate)
        return (x.float() + gate * y.float()).to(x.dtype)

    def forward(self, x, mod, context, rope):
        shift, scale, gate, shift_ff, scale_ff, gate_ff = (self.scale_shift_table + mod.float()).chunk(6, 1)
        a = self.adaln(self.norm1, x, scale, shift)
        x = self.residual(x, self.attn1(a, rope=rope), gate)
        x = x + self.attn2(self.norm2(x.float()).to(x.dtype), context)
        a = self.adaln(self.norm3, x, scale_ff, shift_ff)
        return self.residual(x, self.ffn(a), gate_ff)
