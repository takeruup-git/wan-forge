import torch
from .bench_e2e import Generator, PROMPT, SharedMedia
from .common import cleanup_cuda, parser, save, summary, timed

PROMPTS = [
    PROMPT,
    "Ocean waves rolling onto wet black sand at twilight, steady cinematic shot.",
    "A robin landing softly on a snow-dusted pine branch in morning light.",
    "Gentle rain falling on a quiet Tokyo alley with glowing lanterns.",
    "Golden clouds drifting across a misty mountain ridge at dawn.",
]


def queue(a, rung, media: SharedMedia):
    """Sequential Multi-Prompt Batch Queue Throughput (videos/hr & frames/s)."""
    gen = Generator(a, rung, media=media)
    # Warm up model/graph on first prompt
    for _ in range(a.warmup):
        gen.generate(PROMPTS[0], a.seed)
    times, allocs, reserved = [], [], []

    def batch():
        for i in range(a.count):
            seed = a.seed if a.fixed_seed else a.seed + i
            (_, record), ms = timed(lambda: gen.generate(PROMPTS[i % len(PROMPTS)], seed))
            times.append(ms)
            allocs.append(record["peak_vram_mb"])
            reserved.append(record["peak_reserved_mb"])

    torch.cuda.synchronize()
    _, elapsed = timed(batch)
    out = dict(
        mode="sequential_multi_prompt_batch",
        **summary(times, max(allocs), max(reserved)),
        count=a.count,
        elapsed_ms=elapsed,
        videos_per_hr=a.count * 3600000.0 / elapsed,
        frames_per_s=a.count * a.frames * 1000.0 / elapsed,
        quant_backend=getattr(gen.model, "quant_backend", "bf16"),
        triton_active=gen.model.triton_active,
    )
    del gen
    cleanup_cuda()
    return out


if __name__ == "__main__":
    p = parser()
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--fixed-seed", action="store_true")
    a = p.parse_args()
    media = SharedMedia(a.source)
    # Pre-encode all queue prompts upfront (realistic batch queue preparation)
    for pr in PROMPTS[: a.count]:
        media.encode_prompt(pr)
    results = {}
    for rung in (0, 5, 8):
        results[rung] = queue(a, rung, media)
        results[rung]["speedup"] = results[0]["elapsed_ms"] / results[rung]["elapsed_ms"]
        save(a, "queue", results)
