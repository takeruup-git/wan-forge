import torch


def precompute_rope(grid, dim, device, max_seq_len=1024):
    if dim % 2 != 0:
        raise ValueError(f"RoPE head dimension must be even, got {dim}")
    if any(n <= 0 or n > max_seq_len for n in grid):
        raise ValueError(f"Grid dimensions {grid} must be within 1..{max_seq_len}")
    spatial = 2 * (dim // 6)
    coords = torch.meshgrid(*(torch.arange(n, device=device) for n in grid), indexing="ij")
    angles = []
    for pos, width in zip(coords, (dim - 2 * spatial, spatial, spatial)):
        powers = torch.arange(0, width, 2, dtype=torch.float64, device=device) / width
        angles.append(pos.reshape(-1, 1) * (1 / (10000.0 ** powers)))
    angle = torch.cat(angles, -1).repeat_interleave(2, -1)[None, :, None]
    return angle.cos().float(), angle.sin().float()


def rotate(x, rope):
    if x.shape[-1] % 2 != 0:
        raise ValueError(f"RoPE head dimension must be even, got {x.shape[-1]}")
    a, b = x[..., ::2], x[..., 1::2]
    c, s = rope[0][..., ::2], rope[1][..., 1::2]
    return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2).to(x.dtype)
