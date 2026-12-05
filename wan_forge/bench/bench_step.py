import torch
from .common import cleanup_cuda, mem_stats_mb, noise, parser, save, summary, timed
from ..engine import PromptRunner, configure, denoise
from ..teacache import TeaCache
from ..weights import load_model


@torch.inference_mode()
def measure(a, rung):
    torch.manual_seed(a.seed)
    model = configure(load_model(a.source, "cuda"), rung, strict_gpu=True)
    x = noise(a, a.seed)
    cond, uncond = torch.randn(2, 1, 512, 4096, device="cuda", dtype=x.dtype)
    runner = PromptRunner(model, rung, x, cond, uncond, a.steps, a.threshold)
    t = torch.tensor([500.0], device="cuda", dtype=torch.float32)

    def single_compute_step():
        if rung >= 7:
            runner.tea = TeaCache(a.steps, a.threshold)
        return runner(x, t, 0)

    for _ in range(a.warmup):
        single_compute_step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = [timed(single_compute_step)[1] for _ in range(a.repeat)]
    m = mem_stats_mb()
    rec = dict(
        summary(times, m["peak_vram_mb"], m["peak_reserved_mb"]),
        backend=getattr(model, "quant_backend", "bf16"),
        triton_active=model.triton_active,
        fp8_linear_count=getattr(model, "fp8_linear_count", 0),
        graph_capture_ms=runner.graph_capture_ms,
    )

    # For rungs 7 and 8, also measure amortized per-step time across a real multi-step denoise
    # so TeaCache skip savings are directly observed in per-step metrics.
    if rung >= 7:
        amort_steps = min(10, a.steps)
        amort_times = []
        skip_ratios = []
        for _ in range(min(3, a.repeat)):
            runner.tea = TeaCache(amort_steps, a.threshold)
            _, total_ms = timed(lambda: denoise(runner, x, amort_steps))
            amort_times.append(total_ms / amort_steps)
            skip_ratios.append(runner.tea.skip_ratio)
        rec["amortized_step_p50_ms"] = float(sorted(amort_times)[len(amort_times) // 2])
        rec["amortized_raw_ms"] = amort_times
        rec["amortized_skip_ratio"] = sum(skip_ratios) / len(skip_ratios)

    del runner, model
    cleanup_cuda()
    return rec


if __name__ == "__main__":
    a = parser().parse_args()
    results = {}
    for rung in range(9):
        results[rung] = measure(a, rung)
        eff_ms = results[rung].get("amortized_step_p50_ms", results[rung]["p50_ms"])
        results[rung]["speedup_compute"] = results[0]["p50_ms"] / results[rung]["p50_ms"]
        results[rung]["speedup"] = results[0]["p50_ms"] / eff_ms
        save(a, "step", results)
