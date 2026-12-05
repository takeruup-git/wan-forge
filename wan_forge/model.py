import math
import torch
from torch import nn
from .block import Block
from .config import WanConfig
from .embeddings import Conditioning
from .norms import FP32LayerNorm
from .rope3d import precompute_rope


class WanDiT(nn.Module):
    def __init__(self, c=WanConfig(), use_triton=False):
        super().__init__()
        self.config = c
        d = c.inner_dim
        self.patch_embedding = nn.Conv3d(c.in_channels, d, c.patch_size, stride=c.patch_size)
        self.condition_embedder = Conditioning(c)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.num_layers))
        self.set_triton(use_triton)
        self.scale_shift_table = nn.Parameter(torch.randn(1, 2, d) / d**0.5)
        self.norm_out = FP32LayerNorm(d, c.eps, elementwise_affine=False)
        self.proj_out = nn.Linear(d, math.prod(c.patch_size) * c.out_channels)

    def precompute_cross_kv(self, text):
        projected = self.condition_embedder.text_embedder(text)
        return tuple(b.attn2.cross_kv(projected) for b in self.blocks)

    def precompute_rope(self, frames, height, width):
        grid = tuple(n // p for n, p in zip((frames, height, width), self.config.patch_size))
        return precompute_rope(
            grid,
            self.config.attention_head_dim,
            self.patch_embedding.weight.device,
            max_seq_len=self.config.rope_max_seq_len,
        )

    def forward(self, latent, t, text=None, cross_kv=None, rope=None):
        x, grid, emb, mod = self.prepare(latent, t)
        if rope is None:
            rope = self.precompute_rope(*latent.shape[2:])
        contexts = cross_kv if cross_kv is not None else [self.condition_embedder.text_embedder(text)] * len(self.blocks)
        x = self.run_blocks(x, mod, contexts, rope)
        return self.finish(x, grid, emb)

    def prepare(self, latent, t):
        if any(n % p for n, p in zip(latent.shape[2:], self.config.patch_size)):
            raise ValueError("Latent shape must be divisible by the patch dimensions")
        patches = self.patch_embedding(latent)
        emb, mod = self.condition_embedder.time(t, patches.dtype)
        return patches.flatten(2).transpose(1, 2).contiguous(), patches.shape[2:], emb, mod

    def run_blocks(self, x, mod, contexts, rope):
        for block, context in zip(self.blocks, contexts):
            x = block(x, mod, context, rope)
        return x

    def finish(self, x, grid, emb):
        shift, scale = (self.scale_shift_table + emb[:, None]).chunk(2, 1)
        x = self.proj_out((self.norm_out(x.float()) * (1 + scale) + shift).to(x.dtype))
        x = x.reshape(x.shape[0], *grid, *self.config.patch_size, -1)
        return x.permute(0, 7, 1, 4, 2, 5, 3, 6).flatten(6, 7).flatten(4, 5).flatten(2, 3)

    def cfg(self, x, t, cond, uncond, guidance):
        c = self(x, t, cond)
        u = self(x, t, uncond)
        return u + guidance * (c - u)

    def pack_attention(self):
        for block in self.blocks:
            block.attn1.pack()
            block.attn1.sdpa = block.attn2.sdpa = True
        return self

    def cfg_batched(self, x, t, cross_kv, rope, guidance):
        c, u = self(torch.cat((x, x)), t.repeat(2), cross_kv=cross_kv, rope=rope).chunk(2)
        return u + guidance * (c - u)

    @property
    def triton_active(self) -> bool:
        return bool(self.blocks and getattr(self.blocks[0], "use_triton", False))

    def set_triton(self, enabled=True, strict=False):
        from .kernels.triton_ops import HAS_TRITON
        if enabled and not HAS_TRITON and strict:
            raise RuntimeError("Triton requested with strict=True, but Triton is unavailable")
        active = bool(enabled and HAS_TRITON)
        for b in self.blocks:
            b.use_triton = b.attn1.use_triton = b.attn2.use_triton = active
        return active

    def compile_blocks(self, mode="default"):
        for block in self.blocks:
            block.compile(mode=mode, dynamic=False)
        return self
