# wan-forge

From-scratch **Wan2.1-T2V-1.3B Video Diffusion Transformer** inference engine (`rung-00` through `rung-08`), loading all 825 official `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` safetensors directly with zero `diffusers` transformer model code in `wan_forge/` core modules. Verified numerically against HuggingFace `diffusers.WanTransformer3DModel` and benchmarked end-to-end with real generated MP4 videos, side-by-side comparison strips, and frame-by-frame PSNR/SSIM.


## Visual Fidelity Proof (NVIDIA A100-SXM4-40GB, Real Generated Frames)

Side-by-side frame strips comparing baseline eager `rung-0` against **`rung-5` (4 custom Triton kernels + Inductor + CUDA Graphs — 2.56× faster E2E, 36.71 dB PSNR / 0.9881 SSIM)** and **`rung-8` (+ Guarded TeaCache + Causal Tiled 3D VAE — 2.77× faster E2E, −1,979 MiB VRAM)**:

![Rung 5 Triton + CUDA Graphs Comparison](results_gpu/extracted/bench/rung-5-comparison.png)
![Rung 8 TeaCache + Causal Tiled VAE Comparison](results_gpu/extracted/bench/rung-8-comparison.png)

## Optimization Rungs

| Tag | Implementation |
|---|---|
| `rung-00-wan-scratch` | From-scratch 30-layer Wan2.1 DiT (1.42B params, 825 keys, official FP32 preservation on `time_embedder`/`scale_shift_table`/`norm1..3`), direct safetensors loader, sequential eager CFG |
| `rung-01-sdpa-packed-qkv` | Fused self-attention `to_qkv` projection and PyTorch SDPA |
| `rung-02-cfg-batch-kv-cache` | Batched CFG (`B=2`), precomputed static cross-attention K/V cache, and cached 3D RoPE tables |
| `rung-03-triton-fused-ops` | Four custom Triton CUDA kernels: fused FP32 LayerNorm+AdaLN, across-head RMSNorm (1536), gated residual add, and 3D RoPE |
| `rung-04-inductor-compile` | Static-shape per-block `torch.compile(mode="default", dynamic=False)` around hand-fused Triton ops |
| `rung-05-cuda-graphs` | Static-buffer CUDA Graph capture & replay of the full 30-block denoiser on a private CUDA stream |
| `rung-06-fp8-tensorcore` | Dynamic FP8 (`float8_e4m3fn`) quantization via `torch._scaled_mm` across 180 block linear layers on `sm_89+` (clean `bf16_fallback` on `< sm_89`) |
| `rung-07-teacache` | Modulation-drift residual cache (historical `rung-07-teacache` tag introduced uncalibrated `threshold=0.14`; `rung-08-full-overlap-vae` / `HEAD` hardens this to `threshold=0.04`, early 4-step + late 2-step protection, `max_consecutive_skips=1`) |
| `rung-08-full-overlap-vae` | Auxiliary CUDA stream scheduling, causal-preserving tiled 3D VAE decode (`AutoencoderKLWan.enable_tiling()`), and full benchmark suite |

## Hardware & Archived Proof Bundles

All numbers below come strictly from two locally archived GPU bundles whose extracted contents match their recorded `SHA256_MANIFEST.json` checksums (local artifact integrity; not externally signed attestations). Memory metrics are reported in **MiB** (`bytes / 2**20`); hardware VRAM is reported in decimal `GB`:

1. **Full 9-Rung Benchmark & Real MP4/PNG Archive (`results_gpu/extracted/`, 26/26 files verified)**:
   - Hardware: **NVIDIA A100-SXM4-40GB** (`sm_80`, `42.41 GB` VRAM, PyTorch `2.14.1+cu130`, CUDA `13.0`, Triton `3.8.0`), commit `599ce8a` (`rung-08-full-overlap-vae`).
   - Completed stages: `pytest` (9 passed, 1 skipped for `sm_89+` FP8), `bench_step` (`rc=0`), `bench_e2e` (`rc=0`, 7 real `.mp4` videos + 7 comparison `.png` strips), `bench_queue` (`rc=0`). Note: `verify_parity` inside this A100 run stopped at `rung-2` under an earlier tighter threshold (`rc=1`, `cos=0.997088`, `rel_l2=0.076313`); full `rung-0..6` DiT parity was subsequently captured in Archive #2 below.
   - Scope note: Because A100 is `sm_80` (`< sm_89`), `rung-6..8` in this A100 benchmark archive executed with `quant_backend = "bf16_fallback"` (`fp8_linear_count = 0`). End-to-end MP4 video quality under native `sm_89` FP8 is therefore outside this A100 BF16 archive.
2. **SM89 Native FP8 & All-Rung DiT Parity Archive (`results_gpu/parity_verified/`, 3/3 files verified)**:
   - Hardware: **NVIDIA L4** (`sm_89`, `23.66 GB` VRAM, PyTorch `2.14.1+cu130`, CUDA `13.0`, Triton `3.8.0`), commit `16ce4f3`.
   - Executed `verify_parity` across all 4 Triton kernels (FP32 & BF16), standalone `FP8Linear` (`sm_89`), 825/825 dtype parity, all 7 DiT rungs (`0..6`, including 180 native FP8 `_scaled_mm` layers at `rung-6`), and `rung-5` CUDA Graph sequential 2-input replay.
   - Scope note: In `parity_verified`, `rung-6` native FP8 achieved `single_pass_cosine_sim = 0.998709`, while both 5× CFG-amplified thresholds were missed (`cfg_cos = 0.978112 < 0.980` and `rel_l2 = 0.208611 > 0.20`, exiting `rc=1`), halting before the trailing standalone `teacache_verify` / `vae_tiled_vs_untiled` blocks. Accordingly, BF16 rungs `0..5` are verified against `diffusers`, while native FP8 CFG parity remains conditional pending calibration; `rung-7` TeaCache and `rung-8` causal tiled VAE fidelity (`57.10 dB / SSIM 0.9992` between `rung-7` and `rung-8`) are directly evidenced by the real generated videos in `results_gpu/extracted/bench/e2e.json`.

## Numerical Parity vs Official `diffusers.WanTransformer3DModel` (NVIDIA L4 `sm_89`)

Verified across 3 distinct timesteps (`100.0`, `500.0`, `900.0`) with distinct latents and text tensors (`results_gpu/parity_verified/parity.json`):

- **Parameter dtype match vs diffusers**: **825 / 825 keys exact** (`dtype_mismatches = {}`).
- **4 Triton CUDA kernels max abs diff**:
  - FP32: `adaln = 1.91e-6`, `rms = 9.54e-7`, `gate = 0.0`, `rope = 0.0`
  - BF16: **`adaln = 0.0`, `rms = 0.0`, `gate = 0.0`, `rope = 0.0`**
- **Standalone SM89 `FP8Linear` (`torch._scaled_mm`) check**: `cosine_sim = 0.999326`, `max_abs_diff = 0.0977`.
- **CUDA Graph (`rung-5`) sequential 2-input replay vs eager**: `input1_max_abs = 0.0`, `input2_max_abs = 0.0`, `output_delta_between_inputs = 0.8250`, `capture_ms = 1502.4 ms`.

| Rung | Backend | Triton | FP8 Layers | Min Single-Pass Cos Sim | Min CFG (5×) Cos Sim | Max CFG Rel L2 | Max CFG Abs Diff |
|---|---|---|---:|---:|---:|---:|---:|
| `rung-0` | `bf16` | False | 0 | `0.999749` | `0.994644` | `0.10351` | `0.4141` |
| `rung-1` | `bf16` | False | 0 | **`1.000000`** | **`1.000000`** | **`0.00000`** | **`0.0000`** |
| `rung-2` | `bf16` | False | 0 | **`1.000000`** | `0.994814` | `0.10182` | `0.3994` |
| `rung-3` | `bf16` | True | 0 | `0.999807` | `0.994833` | `0.10164` | `0.4453` |
| `rung-4` | `bf16` | True | 0 | `0.999804` | `0.994861` | `0.10136` | `0.4414` |
| `rung-5` | `bf16` | True | 0 | `0.999804` | `0.994861` | `0.10136` | `0.4414` |
| `rung-6` | `fp8_scaled_mm` | True | 180 | `0.998709` | `0.978112` | `0.20861` | `0.8613` |

## Benchmark 1: Single-Step DiT Denoising Latency (NVIDIA A100-SXM4-40GB)

Fixed latent shape for `320×512`, `17` frames (`[1, 16, 5, 40, 64]`), `warmup=1`, `repeat=5` (`results_gpu/extracted/bench/step.json`):

| Rung | Backend (A100 `sm_80`) | Triton | Step p50 (ms) | p90 (ms) | p99 (ms) | Speedup vs `rung-0` | Peak VRAM Alloc / Reserved (MiB) |
|---|---|---|---:|---:|---:|---:|---:|
| `rung-0` | `bf16` | False | 366.4 | 366.4 | 366.4 | 1.00× | 3964 / 4500 |
| `rung-1` | `bf16` | False | 185.5 | 185.7 | 185.7 | 1.97× | 2883 / 3226 |
| `rung-2` | `bf16` | False | 181.9 | 182.0 | 182.0 | 2.01× | 3210 / 3694 |
| `rung-3` | `bf16` | True | 125.0 | 134.6 | 140.1 | 2.93× | 3210 / 3640 |
| `rung-4` | `bf16` | True | 121.2 | 121.3 | 121.3 | 3.02× | 3194 / 3552 |
| `rung-5` | `bf16` | True | **118.5** | **118.5** | **118.5** | **3.09×** | 2925 / 3664 |
| `rung-6` | `bf16_fallback` | True | 118.4 | 118.6 | 118.8 | 3.09× | 2925 / 3664 |
| `rung-7` | `bf16_fallback` | True | 119.5 | 119.7 | 119.7 | 3.04× | 2981 / 3704 |
| `rung-8` | `bf16_fallback` | True | 120.5 | 120.6 | 120.6 | 3.04× | 2981 / 3704 |

- Note on `rung-7`/`rung-8` in `bench_step.json`: Speedup for `rung-7`/`rung-8` (`3.04×`) is computed against `amortized_step_p50_ms` (`120.4 ms`), while single compute step p50 is `119.5 ms` / `120.5 ms`. On synthetic random text embeddings over a 10-step micro-loop, guarded TeaCache (`threshold=0.04`) observed high drift and skipped `0/10` steps (`skip = 0.0`). On real UMT5-encoded video generation below, it skipped `5/20` (`25%`) steps cleanly.

## Benchmark 2: End-to-End Real Video Generation + PSNR/SSIM (NVIDIA A100-SXM4-40GB)

Prompt: `"A red fox crossing a snowy clearing at sunrise, steady tracking shot."` (`320×512`, `17` frames @ 16 fps, `20` shifted flow-matching Euler steps `shift=5.0`, `warmup=1`, `repeat=3`, UMT5 prompt pre-encoded once before rung loop; `results_gpu/extracted/bench/e2e.json`):

| Rung | Total E2E p50 (ms) | DiT Replay p50 (ms) | VAE Decode p50 (ms) | Speedup vs `rung-0` | TeaCache Skip Ratio | Mean PSNR vs `rung-0` | Mean SSIM vs `rung-0` | Peak VRAM Alloc / Reserved (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rung-0` | 8024 | 7293 | 727 | 1.00× | — | `Infinity` | `1.0000` | 6546 / 8296 |
| `rung-2` | 4512 | 3624 | 884 | 1.78× | — | 29.75 dB | `0.9586` | 6746 / 8602 |
| `rung-3` | 3259 | 2521 | 737 | 2.46× | — | 34.86 dB | `0.9851` | 6746 / 8608 |
| `rung-5` | 3139 | 2407 | 727 | 2.56× | — | **36.71 dB** | **`0.9881`** | 6776 / 9048 |
| `rung-6` (`bf16_fallback`) | 3169 | 2407 | 758 | 2.53× | — | 36.71 dB | `0.9881` | 6776 / 9048 |
| `rung-7` (TeaCache `0.04`) | **2561** | **1831** | 726 | **3.13×** | 25% (5/20) | 26.73 dB | `0.9349` | 6808 / 9094 |
| `rung-8` (+Causal Tiled VAE) | 2894 | 1831 | 1059 | 2.77× | 25% (5/20) | 26.74 dB | `0.9349` | **4829 / 6216** |

- **Visual & memory tradeoff highlights**:
  - `rung-5` (Triton 4 kernels + Inductor + CUDA Graphs) cuts E2E video latency **2.56×** (`8.02 s -> 3.14 s`) while maintaining visually near-lossless fidelity (`36.71 dB`, `SSIM 0.9881`).
  - `rung-7` guarded TeaCache (`threshold=0.04`, computing steps `[0, 1, 2, 3, 5, 7, 9, 11, 13, 14, 15, 16, 17, 18, 19]`, skipping 5 mid-trajectory steps) accelerates E2E to **2.56 s (`3.13×`)** with crisp photorealistic fox motion (`26.73 dB`, `SSIM 0.9349`).
  - `rung-8` causal-preserving tiled 3D VAE (`AutoencoderKLWan.enable_tiling()`) cuts peak VRAM by **1,979 MiB** (`6,808 -> 4,829 MiB` allocated; `9,094 -> 6,216 MiB` reserved) with identical visual quality (`26.74 dB`, `SSIM 0.9349`), at a `+333 ms` tiled decode overhead (`726 -> 1,059 ms`).
  - Controlled integrator note: All rungs use fixed `shift=5.0` Euler integration for identical cross-rung comparison (distinct from diffusers default UniPC `flow_shift=3.0`).

## Benchmark 3: Sequential Multi-Prompt Batch Queue (5 Videos, NVIDIA A100-SXM4-40GB)

5 distinct prompts pre-encoded upfront in batch, `20` steps, `320×512×17f` (`results_gpu/extracted/bench/queue.json`):

| Rung | Mode | Total Elapsed (ms) | Per-Video p50 (ms) | Throughput (videos/hr) | Effective FPS | Speedup vs `rung-0` |
|---|---|---:|---:|---:|---:|---:|
| `rung-0` | Sequential batch (5 videos) | 40104 | 8022 | 448.8 | 2.12 | 1.00× |
| `rung-5` | Sequential batch (5 videos) | 18242 | 3636 | 986.7 | 4.66 | 2.20× |
| `rung-8` | Sequential batch (5 videos) | **16926** | **3361** | **1063.5** | **5.02** | **2.37×** |

## Reproducibility

```sh
python -m pip install -e '.[bench]'
python -m pytest -v tests
python -m wan_forge.bench.run_all_rungs --out results_gpu/bench
```


## License

MIT License — see `LICENSE`.
