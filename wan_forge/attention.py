import torch
from torch import nn
from .norms import RMSNormAcrossHeads
from .rope3d import rotate


from .kernels.triton_ops import triton_rmsnorm, triton_rope3d


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c.inner_dim
        self.heads = c.num_attention_heads
        self.to_q = nn.Linear(d, d)
        self.to_k = nn.Linear(d, d)
        self.to_v = nn.Linear(d, d)
        self.norm_q = RMSNormAcrossHeads(d, eps=c.eps)
        self.norm_k = RMSNormAcrossHeads(d, eps=c.eps)
        self.to_out = nn.Sequential(nn.Linear(d, d))

    @torch.no_grad()
    def pack(self):
        layers = (self.to_q, self.to_k, self.to_v)
        d = self.to_q.in_features
        self.to_qkv = nn.Linear(d, d * 3, device=self.to_q.weight.device, dtype=self.to_q.weight.dtype)
        self.to_qkv.weight.copy_(torch.cat([layer.weight for layer in layers]))
        self.to_qkv.bias.copy_(torch.cat([layer.bias for layer in layers]))
        del self.to_q, self.to_k, self.to_v

    def rms(self, layer, x):
        if getattr(self, "use_triton", False) and x.is_cuda:
            return triton_rmsnorm(x, layer.weight, layer.eps)
        return layer(x)

    def cross_kv(self, text):
        return self.rms(self.norm_k, self.to_k(text)), self.to_v(text)

    def forward(self, x, context=None, rope=None):
        src = x if context is None else context
        if isinstance(context, tuple):
            q, (k, v) = self.to_q(x), context
        elif hasattr(self, "to_qkv"):
            q, k, v = self.to_qkv(x).chunk(3, -1)
        else:
            q, k, v = self.to_q(x), self.to_k(src), self.to_v(src)
        q = self.rms(self.norm_q, q)
        if not isinstance(context, tuple):
            k = self.rms(self.norm_k, k)
        q, k, v = (a.unflatten(-1, (self.heads, -1)) for a in (q, k, v))
        if rope is not None:
            if getattr(self, "use_triton", False) and x.is_cuda:
                q, k = triton_rope3d(q, *rope), triton_rope3d(k, *rope)
            else:
                q, k = rotate(q, rope), rotate(k, rope)
        q, k, v = (a.transpose(1, 2).contiguous() for a in (q, k, v))
        if getattr(self, "sdpa", False):
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        else:
            scores = (q @ k.transpose(-2, -1)) * q.shape[-1] ** -0.5
            out = scores.softmax(-1, dtype=torch.float32).to(v.dtype) @ v
        return self.to_out(out.transpose(1, 2).flatten(2))
