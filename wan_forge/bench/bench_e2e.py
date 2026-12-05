import numpy as np
import torch
import imageio.v3 as iio
from PIL import Image
from diffusers import AutoencoderKLWan
from transformers import AutoTokenizer, UMT5EncoderModel
from skimage.metrics import structural_similarity
from .common import cleanup_cuda, mem_stats_mb, noise, parser, save, summary, timed
from ..engine import PromptRunner, configure, decode_vae_tiled, denoise
from ..weights import load_model

PROMPT = "A red fox crossing a snowy clearing at sunrise, steady tracking shot."


class SharedMedia:
    """Loads UMT5-XXL tokenizer/encoder and AutoencoderKLWan once across all rungs."""

    def __init__(self, source: str):
        self.source = source
        self.tokenizer = AutoTokenizer.from_pretrained(source, subfolder="tokenizer")
        self.encoder = UMT5EncoderModel.from_pretrained(
            source, subfolder="text_encoder", torch_dtype=torch.bfloat16
        ).eval()
        self.vae = AutoencoderKLWan.from_pretrained(
            source, subfolder="vae", torch_dtype=torch.float32
        ).eval()
        self._prompt_cache = {}

    @torch.inference_mode()
    def encode_prompt(self, prompt: str):
        if prompt in self._prompt_cache:
            c_cpu, u_cpu, enc_ms = self._prompt_cache[prompt]
            return c_cpu.cuda(), u_cpu.cuda(), enc_ms

        def _enc():
            inputs = self.tokenizer(
                [prompt, ""],
                padding="max_length",
                max_length=512,
                truncation=True,
                return_tensors="pt",
            ).to("cuda")
            self.encoder.cuda()
            text = self.encoder(**inputs).last_hidden_state
            self.encoder.cpu()
            text = text * inputs.attention_mask.unsqueeze(-1)
            c, u = text.chunk(2)
            return c.cpu(), u.cpu()

        (c_cpu, u_cpu), enc_ms = timed(_enc)
        cleanup_cuda()
        self._prompt_cache[prompt] = (c_cpu, u_cpu, enc_ms)
        return c_cpu.cuda(), u_cpu.cuda(), enc_ms

    @torch.inference_mode()
    def decode_latent(self, latent: torch.Tensor, tiled: bool):
        def _dec():
            self.vae.cuda()
            cfg = self.vae.config
            std = torch.tensor(cfg.latents_std, device=latent.device).view(1, -1, 1, 1, 1)
            mean = torch.tensor(cfg.latents_mean, device=latent.device).view_as(std)
            z = latent.float() * std + mean
            y = decode_vae_tiled(self.vae, z) if tiled else self.vae.decode(z, return_dict=False)[0]
            self.vae.cpu()
            return ((y[0].permute(1, 2, 3, 0).clamp(-1, 1) + 1.0) * 127.5).round().byte().cpu().numpy()

        frames, vae_ms = timed(_dec)
        return frames, vae_ms


class Generator:
    def __init__(self, a, rung, media: SharedMedia | None = None):
        self.args, self.rung = a, rung
        self.media = media if media is not None else SharedMedia(a.source)
        self.model = configure(load_model(a.source, "cuda"), rung, strict_gpu=True)

    @torch.inference_mode()
    def generate(self, prompt, seed, runner_cache=None):
        a = self.args
        x = noise(a, seed)
        c, u, text_encode_ms = self.media.encode_prompt(prompt)

        torch.cuda.reset_peak_memory_stats()

        def build_and_diffuse():
            if runner_cache is not None and prompt in runner_cache:
                runner = runner_cache[prompt]
                if runner.tea is not None:
                    from ..teacache import TeaCache
                    runner.tea = TeaCache(a.steps, a.threshold)
                capture_ms = 0.0
            else:
                runner = PromptRunner(self.model, self.rung, x, c, u, a.steps, a.threshold)
                capture_ms = runner.graph_capture_ms
                if runner_cache is not None:
                    runner_cache[prompt] = runner

            latent, replay_ms = timed(lambda: denoise(runner, x, a.steps))
            stats = {}
            if runner.tea:
                stats = dict(
                    cache_mode=runner.tea.cache_mode,
                    steps_computed=runner.tea.steps_computed,
                    steps_skipped=runner.tea.steps_skipped,
                    skip_ratio=runner.tea.skip_ratio,
                )
            return latent, capture_ms, replay_ms, stats

        (latent, capture_ms, replay_ms, stats), dit_total_ms = timed(build_and_diffuse)
        dit_mem = mem_stats_mb()

        torch.cuda.reset_peak_memory_stats()
        frames, vae_ms = self.media.decode_latent(latent, tiled=(self.rung == 8))
        vae_mem = mem_stats_mb()

        return frames, dict(
            text_encode_ms=text_encode_ms,
            graph_capture_ms=capture_ms,
            dit_replay_ms=replay_ms,
            dit_ms=dit_total_ms,
            vae_ms=vae_ms,
            dit_peak_mb=dit_mem["peak_vram_mb"],
            dit_reserved_mb=dit_mem["peak_reserved_mb"],
            vae_peak_mb=vae_mem["peak_vram_mb"],
            vae_reserved_mb=vae_mem["peak_reserved_mb"],
            peak_vram_mb=max(dit_mem["peak_vram_mb"], vae_mem["peak_vram_mb"]),
            peak_reserved_mb=max(dit_mem["peak_reserved_mb"], vae_mem["peak_reserved_mb"]),
            **stats,
        )


def quality(ref, frames):
    rows = []
    for x, y in zip(ref, frames, strict=True):
        mse = np.square(x.astype(np.float64) - y).mean()
        rows.append(
            dict(
                psnr_db=float(10 * np.log10(255**2 / mse)) if mse else "Infinity",
                ssim=float(structural_similarity(x, y, data_range=255, channel_axis=-1)),
            )
        )
    finite_psnr = [r["psnr_db"] for r in rows if isinstance(r["psnr_db"], float)]
    mean_psnr = float(np.mean(finite_psnr)) if finite_psnr else "Infinity"
    mean_ssim = float(np.mean([r["ssim"] for r in rows]))
    return rows, mean_psnr, mean_ssim


def e2e(a):
    media = SharedMedia(a.source)
    # Pre-encode the benchmark prompt once before loading DiT so UMT5 never contends with DiT VRAM
    media.encode_prompt(a.prompt)
    results = {}
    ref = None
    e2e_reps = min(3, a.repeat)
    for rung in a.rungs:
        gen = Generator(a, rung, media=media)
        # Keep runner_cache for steady-state replay timing after warmup captures the CUDA Graph
        runner_cache = {}
        for _ in range(a.warmup):
            gen.generate(a.prompt, a.seed, runner_cache=runner_cache)
        torch.cuda.synchronize()
        times, records = [], []
        for _ in range(e2e_reps):
            (frames, record), ms = timed(lambda: gen.generate(a.prompt, a.seed, runner_cache=runner_cache))
            records.append(record)
            times.append(ms)
        peak_alloc = max(r["peak_vram_mb"] for r in records)
        peak_res = max(r["peak_reserved_mb"] for r in records)
        if rung == 0:
            ref = frames
        a.out.mkdir(parents=True, exist_ok=True)
        iio.imwrite(a.out / f"rung-{rung}.mp4", frames, fps=16, codec="libx264")
        indices = np.linspace(0, len(frames) - 1, 5, dtype=int)
        strip = np.vstack([np.hstack(video[indices]) for video in (ref, frames)])
        Image.fromarray(strip).save(a.out / f"rung-{rung}-comparison.png")
        frame_rows, mean_psnr, mean_ssim = quality(ref, frames)
        results[rung] = dict(
            summary(times, peak_alloc, peak_res),
            records=records,
            mean_psnr_db=mean_psnr,
            mean_ssim=mean_ssim,
            frames=frame_rows,
            dit=summary(
                [r["dit_replay_ms"] for r in records],
                max(r["dit_peak_mb"] for r in records),
                max(r["dit_reserved_mb"] for r in records),
            ),
            vae=summary(
                [r["vae_ms"] for r in records],
                max(r["vae_peak_mb"] for r in records),
                max(r["vae_reserved_mb"] for r in records),
            ),
            quant_backend=getattr(gen.model, "quant_backend", "bf16"),
            triton_active=gen.model.triton_active,
            fp8_linear_count=getattr(gen.model, "fp8_linear_count", 0),
        )
        results[rung]["speedup"] = results[0]["p50_ms"] / results[rung]["p50_ms"]
        save(a, "e2e", results)
        del runner_cache, gen
        cleanup_cuda()


if __name__ == "__main__":
    p = parser()
    p.add_argument("--prompt", default=PROMPT)
    p.add_argument("--rungs", nargs="+", type=int, default=[0, 2, 3, 5, 6, 7, 8])
    a = p.parse_args()
    a.rungs = list(dict.fromkeys([0, *a.rungs]))
    e2e(a)
