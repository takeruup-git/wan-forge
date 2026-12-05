import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

HAS_TRITON = triton is not None

if HAS_TRITON:
    @triton.jit
    def _adaln(X, S, T, Y, N: tl.constexpr, D: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        i = tl.arange(0, BLOCK)
        x = tl.load(X + row * D + i, i < D, 0).to(tl.float32)
        centered = tl.where(i < D, x - tl.sum(x, 0) / D, 0.)
        norm = centered * tl.rsqrt(tl.sum(centered * centered, 0) / D + EPS)
        scale = tl.load(S + row // N * D + i, i < D, 0).to(tl.float32)
        shift = tl.load(T + row // N * D + i, i < D, 0).to(tl.float32)
        tl.store(Y + row * D + i, norm * (1 + scale) + shift, i < D)

    @triton.jit
    def _rms(X, W, Y, D: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        i = tl.arange(0, BLOCK)
        x = tl.load(X + row * D + i, i < D, 0).to(tl.float32)
        weight = tl.load(W + i, i < D, 0).to(tl.float32)
        tl.store(Y + row * D + i, x * tl.rsqrt(tl.sum(x * x, 0) / D + EPS) * weight, i < D)

    @triton.jit
    def _gate(X, Y, G, OUT, N: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        i = tl.arange(0, BLOCK)
        offset = row * D + i
        x = tl.load(X + offset, i < D, 0).to(tl.float32)
        y = tl.load(Y + offset, i < D, 0).to(tl.float32)
        gate = tl.load(G + row // N * D + i, i < D, 0).to(tl.float32)
        tl.store(OUT + offset, x + y * gate, i < D)

    @triton.jit
    def _rope(X, C, S, Y, L: tl.constexpr, H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        i = tl.arange(0, BLOCK)
        pos = (row // H % L) * D
        x = tl.load(X + row * D + i, i < D, 0).to(tl.float32)
        pair = tl.load(X + row * D + (i ^ 1), i < D, 0).to(tl.float32)
        cos = tl.load(C + pos + (i // 2 * 2), i < D, 0).to(tl.float32)
        sin = tl.load(S + pos + (i // 2 * 2 + 1), i < D, 0).to(tl.float32)
        tl.store(Y + row * D + i, x * cos + tl.where(i % 2 == 0, -pair, pair) * sin, i < D)


def _check_mod_shape(name: str, tensor: torch.Tensor, batch: int, dim: int) -> None:
    if tensor.shape not in ((batch, 1, dim), (batch, dim)):
        raise ValueError(f"{name} must have shape ({batch}, 1, {dim}) or ({batch}, {dim}), got {tuple(tensor.shape)}")


@torch.compiler.disable
def _launch(kernel, x, args, sizes):
    if not HAS_TRITON:
        raise RuntimeError("Triton is not installed; cannot launch CUDA Triton kernel")
    x = x.contiguous()
    out = torch.empty_like(x)
    d = x.shape[-1]
    kernel[(x.numel() // d,)](
        x,
        *(a.contiguous() for a in args),
        out,
        *sizes,
        BLOCK=triton.next_power_of_2(d),
        enable_fp_fusion=False,
    )
    return out


def triton_layernorm_adaln(x, scale, shift, eps=1e-6):
    if x.ndim != 3:
        raise ValueError(f"Expected 3D input (B, N, D), got {tuple(x.shape)}")
    b, _, d = x.shape
    _check_mod_shape("scale", scale, b, d)
    _check_mod_shape("shift", shift, b, d)
    return _launch(_adaln, x, (scale, shift), (*x.shape[1:], eps))


def triton_rmsnorm(x, weight, eps=1e-6):
    d = x.shape[-1]
    if weight.shape != (d,):
        raise ValueError(f"RMSNorm weight must have shape ({d},), got {tuple(weight.shape)}")
    return _launch(_rms, x, (weight,), (d, eps))


def triton_gated_residual_add(x, y, gate):
    if x.ndim != 3 or x.shape != y.shape:
        raise ValueError(f"Expected matching 3D tensors (B, N, D), got {tuple(x.shape)} vs {tuple(y.shape)}")
    b, _, d = x.shape
    _check_mod_shape("gate", gate, b, d)
    return _launch(_gate, x, (y, gate), x.shape[1:])


def triton_rope3d(x, freqs_cos, freqs_sin):
    if x.ndim != 4:
        raise ValueError(f"Expected 4D tensor (B, L, H, D), got {tuple(x.shape)}")
    _, seq_len, _, dim = x.shape
    if dim % 2 != 0:
        raise ValueError(f"RoPE head dimension must be even, got {dim}")
    expected_rope = (1, seq_len, 1, dim)
    if tuple(freqs_cos.shape) != expected_rope or tuple(freqs_sin.shape) != expected_rope:
        raise ValueError(f"RoPE table must have shape {expected_rope}, got {tuple(freqs_cos.shape)}")
    return _launch(_rope, x, (freqs_cos, freqs_sin), x.shape[1:])
