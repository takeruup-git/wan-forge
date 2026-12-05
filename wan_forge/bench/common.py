import argparse
import gc
import json
import time
from pathlib import Path
import numpy as np
import torch


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return n


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--steps", type=positive, default=20)
    p.add_argument("--height", type=positive, default=320)
    p.add_argument("--width", type=positive, default=512)
    p.add_argument("--frames", type=positive, default=17)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--warmup", type=positive, default=1)
    p.add_argument("--repeat", type=positive, default=5)
    p.add_argument("--threshold", type=float, default=0.04)
    return p


def noise(args, seed):
    if args.frames <= 0 or args.height <= 0 or args.width <= 0:
        raise ValueError("Frames, height, and width must be positive")
    if (args.frames - 1) % 4 or args.height % 16 or args.width % 16:
        raise ValueError("Use 4k+1 frames and spatial dimensions divisible by 16")
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(
        1,
        16,
        (args.frames + 3) // 4,
        args.height // 8,
        args.width // 8,
        generator=g,
        device="cuda",
        dtype=torch.bfloat16,
    )


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, (time.perf_counter() - start) * 1000.0


def mem_stats_mb():
    return {
        "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mb": torch.cuda.max_memory_reserved() / 2**20,
    }


def cleanup_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def summary(times, peak_alloc_mb, peak_reserved_mb=None):
    out = dict(
        zip(("p50_ms", "p90_ms", "p99_ms"), np.percentile(times, [50, 90, 99]).tolist()),
        raw_ms=times,
        peak_vram_mb=peak_alloc_mb,
    )
    if peak_reserved_mb is not None:
        out["peak_reserved_mb"] = peak_reserved_mb
    return out


def save(args, name, data):
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / (name + ".json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)
