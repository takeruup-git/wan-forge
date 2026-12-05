import time
import torch


class CUDAGraphRunner:
    """Capture a fixed prompt and shape. Output storage is reused on replay."""

    @torch.inference_mode()
    def __init__(self, fn, *inputs, warmup=3):
        self.fn = fn
        self.inputs = tuple(x.clone() for x in inputs)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(warmup):
                fn(*self.inputs)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = fn(*self.inputs)
        torch.cuda.synchronize()
        self.capture_ms = (time.perf_counter() - t0) * 1000.0

    @torch.inference_mode()
    def __call__(self, *inputs):
        if len(inputs) != len(self.inputs):
            raise ValueError("Graph input count changed")
        for dest, src in zip(self.inputs, inputs):
            if (dest.shape, dest.dtype, dest.device) != (src.shape, src.dtype, src.device):
                raise ValueError("Graph input signature changed")
            dest.copy_(src)
        self.graph.replay()
        return self.output


def configure(model, rung, strict_gpu=True):
    if rung not in range(9):
        raise ValueError("Expected rung 0 through 8")
    is_cuda = model.patch_embedding.weight.is_cuda
    if rung >= 1:
        model.pack_attention()
    model.set_triton(rung >= 3, strict=bool(strict_gpu and is_cuda))
    if rung >= 6:
        from .fp8_linear import enable_fp8
        enable_fp8(model, strict=bool(strict_gpu and is_cuda and torch.cuda.get_device_capability() >= (8, 9)))
    else:
        model.quant_backend = "bf16"
        model.fp8_linear_count = 0
    if rung >= 4:
        model.compile_blocks()
    return model


class PromptRunner:
    @torch.inference_mode()
    def __init__(self, model, rung, x, cond, uncond, steps, threshold=0.04, guidance=5.0):
        from .teacache import TeaCache
        self.model, self.rung = model, rung
        self.cond, self.uncond, self.guidance = cond, uncond, guidance
        self.graph = None
        self.graph_capture_ms = 0.0
        self.tea = TeaCache(steps, threshold) if rung >= 7 else None
        if rung >= 2:
            self.kv = model.precompute_cross_kv(torch.cat((cond, uncond)))
            self.rope = model.precompute_rope(*x.shape[2:])
        if rung >= 5:
            kv, rope = self.kv, self.rope

            def predict(latent, t):
                tokens, grid, emb, mod = model.prepare(latent, t)
                y = model.run_blocks(tokens, mod, kv, rope)
                output = model.finish(y, grid, emb)
                return (output, y - tokens) if rung >= 7 else output

            self.graph = CUDAGraphRunner(
                predict,
                torch.cat((x, x)),
                x.new_zeros(2 * x.shape[0], dtype=torch.float32),
            )
            self.graph_capture_ms = self.graph.capture_ms

    @torch.inference_mode()
    def __call__(self, x, t, step):
        if self.rung < 2:
            return self.model.cfg(x, t, self.cond, self.uncond, self.guidance)
        latent, t = torch.cat((x, x)), t.repeat(2)
        if self.tea:
            out = self.tea.forward(self.model, latent, t, self.kv, self.rope, step, self.graph)
        elif self.graph:
            out = self.graph(latent, t)
        else:
            out = self.model(latent, t, cross_kv=self.kv, rope=self.rope)
        c, u = out.chunk(2)
        return u + self.guidance * (c - u)


def denoise(runner, noise, steps, shift=5.0):
    """Shifted flow-matching Euler integration with FP32 latent accumulation.

    Note: Uses fixed shift=5.0 Euler across all rungs for controlled apples-to-apples
    timing and PSNR/SSIM comparison (distinct from diffusers default UniPC flow_shift=3.0).
    """
    x = noise.float()
    sigmas = torch.linspace(1, 0, steps + 1, device=x.device)
    sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
    aux = torch.cuda.Stream() if (runner.rung == 8 and x.is_cuda) else None
    main = torch.cuda.current_stream() if x.is_cuda else None
    if aux:
        aux.wait_stream(main)

    def prepare(i):
        return (sigmas[i] * 1000).expand(x.shape[0]), sigmas[i + 1] - sigmas[i]

    current = prepare(0)
    for i in range(steps):
        t, delta = current
        velocity = runner(x.to(noise.dtype), t, i)
        if i + 1 < steps:
            if aux:
                with torch.cuda.stream(aux):
                    current = prepare(i + 1)
                    ready = aux.record_event()
            else:
                current = prepare(i + 1)
        x = x + velocity.float() * delta
        if aux:
            t.record_stream(main)
            delta.record_stream(main)
            if i + 1 < steps:
                main.wait_event(ready)
    return x.to(noise.dtype)


def decode_vae_tiled(vae, latent):
    """Causal-preserving tiled 3D VAE decode.

    Uses diffusers AutoencoderKLWan's built-in causal tiling when available so temporal
    causal convolution cache state is preserved without seam artifacts; falls back to
    spatial-only overlapping blend preserving full temporal span otherwise.
    """
    if hasattr(vae, "enable_tiling") and hasattr(vae, "disable_tiling"):
        vae.enable_tiling()
        try:
            return vae.decode(latent, return_dict=False)[0]
        finally:
            vae.disable_tiling()
    return tiled_vae_decode(vae, latent, tile=(latent.shape[2], 24, 32), overlap=(1, 8, 8))


def tiled_vae_decode(vae, latent, tile=(4, 24, 32), overlap=(2, 8, 8)):
    """Blend overlapping spatial/temporal VAE windows in decoded pixel coordinates."""
    from itertools import product
    dims = latent.shape[2:]
    lengths = [(dims[0] - 1) * 4 + 1, dims[1] * 8, dims[2] * 8]
    total = latent.new_zeros((latent.shape[0], 3, *lengths), dtype=torch.float32)
    counts = total.new_zeros((1, 1, *lengths))
    starts = []
    for n, width, margin in zip(dims, tile, overlap):
        if width >= n:
            starts.append([0])
            continue
        if not 0 < margin < width:
            raise ValueError("Overlap must be positive and smaller than tile")
        last = max(0, n - width)
        starts.append(sorted(set([*range(0, last, width - margin), last])))
    for origin in product(*starts):
        slices = tuple(slice(i, min(i + w, n)) for i, w, n in zip(origin, tile, dims))
        pixels = vae.decode(latent[(..., *slices)], return_dict=False)[0].float()
        window = pixels.new_ones(pixels.shape[2:])
        dest = []
        for axis, (start, factor, margin, n) in enumerate(zip(origin, (4, 8, 8), overlap, lengths)):
            lo = start * factor
            size = pixels.shape[axis + 2]
            hi = lo + size
            dest.append(slice(lo, hi))
            edge = torch.arange(1, size + 1, device=pixels.device).float()
            weights = torch.ones_like(edge)
            if lo:
                weights *= (edge / (margin * factor)).clamp_max(1)
            if hi < n:
                weights *= edge.flip((0,)).div(margin * factor).clamp_max(1)
            shape = [1, 1, 1]
            shape[axis] = size
            window *= weights.reshape(shape)
        total[(..., *dest)] += pixels * window
        counts[(..., *dest)] += window
    return total / counts
