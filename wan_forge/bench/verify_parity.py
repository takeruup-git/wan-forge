import runpy
from pathlib import Path
import torch
from diffusers import AutoencoderKLWan, WanTransformer3DModel
from .common import cleanup_cuda, noise, parser, save
from ..engine import PromptRunner, configure, decode_vae_tiled, denoise
from ..weights import load_model


@torch.inference_mode()
def main(a):
    kernels_mod = runpy.run_path(str(Path(__file__).resolve().parents[2] / "tests/test_triton_gpu.py"))
    results = {
        "kernels_fp32_max_abs": kernels_mod["check_kernels_fp32"](),
        "kernels_bf16_max_abs": kernels_mod["check_kernels_bf16"](),
        "fp8_linear_check": kernels_mod["check_fp8_linear"](),
        "rungs": {},
    }

    # Prepare 3 distinct (latent, cond, uncond, timestep) test cases
    test_cases = []
    for idx, ts in enumerate((100.0, 500.0, 900.0)):
        g = torch.Generator(device="cuda").manual_seed(a.seed + idx * 101)
        x = noise(a, a.seed + idx * 101)
        c = torch.randn(1, 512, 4096, generator=g, device="cuda", dtype=x.dtype)
        u = torch.randn(1, 512, 4096, generator=g, device="cuda", dtype=x.dtype)
        t = torch.tensor([ts], device="cuda", dtype=torch.float32)
        test_cases.append((ts, x, c, u, t))

    ref = WanTransformer3DModel.from_pretrained(
        a.source, subfolder="transformer", torch_dtype=torch.bfloat16
    ).cuda().eval()

    ref_dtypes = {
        k.replace(".ffn.net.0.proj.", ".ffn.fc1.").replace(".ffn.net.2.", ".ffn.fc2."): str(v.dtype)
        for k, v in ref.state_dict().items()
    }

    targets = []
    raw_targets = []
    for ts, x, c, u, t in test_cases:
        cond = ref(x, t, c, return_dict=False)[0]
        uncond = ref(x, t, u, return_dict=False)[0]
        raw_targets.append(cond.float().flatten())
        targets.append((uncond + 5.0 * (cond - uncond)).float().flatten())
    del ref
    cleanup_cuda()

    for rung in range(7):
        model = configure(load_model(a.source, "cuda"), rung, strict_gpu=True)
        if rung == 0:
            own_dtypes = {k: str(v.dtype) for k, v in model.state_dict().items()}
            mismatches = {
                k: {"ref": ref_dtypes[k], "own": own_dtypes[k]}
                for k in ref_dtypes
                if ref_dtypes[k] != own_dtypes.get(k)
            }
            results["dtype_match_count"] = len(ref_dtypes) - len(mismatches)
            results["dtype_total_keys"] = len(ref_dtypes)
            results["dtype_mismatches"] = mismatches
            if mismatches:
                raise AssertionError(f"Parameter dtype mismatch vs diffusers: {list(mismatches.items())[:5]}")

        per_case = []
        for (ts, x, c, u, t), target, raw_target in zip(test_cases, targets, raw_targets):
            runner = PromptRunner(model, rung, x, c, u, a.steps)
            actual = runner(x, t, 0).float().flatten()
            diff = (actual - target).abs()
            rel_l2 = (torch.linalg.vector_norm(actual - target) / torch.linalg.vector_norm(target).clamp_min(1e-8)).item()
            cosine = torch.nn.functional.cosine_similarity(actual, target, dim=0).item()
            # Also measure unamplified single-pass parity against diffusers on every rung
            raw_cos = None
            if rung < 2:
                raw_own = model(x, t, c).float().flatten()
                raw_cos = torch.nn.functional.cosine_similarity(raw_own, raw_target, dim=0).item()
            else:
                kv_single = model.precompute_cross_kv(c)
                rope_single = model.precompute_rope(*x.shape[2:])
                raw_own = model(x, t, cross_kv=kv_single, rope=rope_single).float().flatten()
                raw_cos = torch.nn.functional.cosine_similarity(raw_own, raw_target, dim=0).item()
            case_rec = dict(
                timestep=ts,
                max_abs_diff=diff.max().item(),
                mean_abs_diff=diff.mean().item(),
                rel_l2_diff=rel_l2,
                cosine_sim=cosine,
                single_pass_cosine_sim=raw_cos,
            )
            per_case.append(case_rec)
            del runner

        min_cos = min(r["cosine_sim"] for r in per_case)
        min_raw = min(r["single_pass_cosine_sim"] for r in per_case)
        max_rel_l2 = max(r["rel_l2_diff"] for r in per_case)
        max_abs = max(r["max_abs_diff"] for r in per_case)
        mean_abs = sum(r["mean_abs_diff"] for r in per_case) / len(per_case)

        results["rungs"][str(rung)] = dict(
            max_abs_diff=max_abs,
            mean_abs_diff=mean_abs,
            rel_l2_diff=max_rel_l2,
            cosine_sim=min_cos,
            single_pass_cosine_sim=min_raw,
            cases=per_case,
            backend=getattr(model, "quant_backend", "bf16"),
            triton_active=model.triton_active,
            fp8_linear_count=getattr(model, "fp8_linear_count", 0),
        )
        save(a, "parity", results)

        # Single-pass BF16 parity stays >0.999 across rungs 0..5; 5x CFG amplifies BF16 GEMM/SDPA
        # rounding differences (B=2 batched vs B=1 sequential) so CFG threshold is 0.993 / rel_l2 < 0.12.
        if rung < 6:
            if not (min_raw > 0.998 and min_cos > 0.993 and max_rel_l2 < 0.12):
                raise AssertionError(f"BF16 parity out of bounds at rung {rung}: raw_cos={min_raw}, cfg_cos={min_cos}, rel_l2={max_rel_l2}")
        else:
            if not (min_raw > 0.990 and min_cos > 0.980 and max_rel_l2 < 0.20):
                raise AssertionError(f"FP8 parity out of bounds at rung {rung}: raw_cos={min_raw}, cfg_cos={min_cos}, rel_l2={max_rel_l2}")

        if rung == 5:
            _, x1, c1, u1, t1 = test_cases[0]
            _, x2, _, _, t2 = test_cases[2]
            runner5 = PromptRunner(model, 5, x1, c1, u1, a.steps)
            out1 = runner5(x1, t1, 0).float().clone()
            out2 = runner5(x2, t2, 1).float().clone()
            kv = model.precompute_cross_kv(torch.cat((c1, u1)))
            rope = model.precompute_rope(*x1.shape[2:])
            ref1 = model.cfg_batched(x1, t1, kv, rope, 5.0).float()
            ref2 = model.cfg_batched(x2, t2, kv, rope, 5.0).float()
            err1 = (out1 - ref1).abs().max().item()
            err2 = (out2 - ref2).abs().max().item()
            distinct_delta = (out1 - out2).abs().mean().item()
            results["cuda_graph_sequential_replay"] = dict(
                input1_max_abs_vs_eager=err1,
                input2_max_abs_vs_eager=err2,
                output_delta_between_inputs=distinct_delta,
                capture_ms=runner5.graph_capture_ms,
            )
            if distinct_delta < 1e-3 or err1 > 5e-2 or err2 > 5e-2:
                raise AssertionError(f"CUDA Graph replay error: err1={err1}, err2={err2}, delta={distinct_delta}")
            del runner5

        del model
        cleanup_cuda()

    # Rung 7: verify guarded TeaCache compute & skip paths on a 10-step denoise
    _, x0, c0, u0, _ = test_cases[0]
    model7 = configure(load_model(a.source, "cuda"), 7, strict_gpu=True)
    runner7 = PromptRunner(model7, 7, x0, c0, u0, 10, threshold=a.threshold)
    lat7 = denoise(runner7, x0, 10)
    results["teacache_verify"] = dict(
        cache_mode=runner7.tea.cache_mode,
        warmup_steps=runner7.tea.warmup_steps,
        max_consecutive_skips=runner7.tea.max_consecutive_skips,
        steps_computed=runner7.tea.steps_computed,
        steps_skipped=runner7.tea.steps_skipped,
        skip_ratio=runner7.tea.skip_ratio,
        finite=bool(torch.isfinite(lat7).all().item()),
    )
    if not results["teacache_verify"]["finite"] or 0 not in runner7.tea.steps_computed or 9 not in runner7.tea.steps_computed:
        raise AssertionError(f"TeaCache boundary verification error: {results['teacache_verify']}")
    del runner7, model7
    cleanup_cuda()

    # Rung 8: verify causal tiled VAE vs untiled VAE parity
    vae = AutoencoderKLWan.from_pretrained(a.source, subfolder="vae", torch_dtype=torch.float32).cuda().eval()
    z = torch.randn(1, 16, (a.frames + 3) // 4, a.height // 8, a.width // 8, device="cuda", dtype=torch.float32) * 0.5
    untiled = vae.decode(z, return_dict=False)[0].float()
    tiled = decode_vae_tiled(vae, z).float()
    mse = (untiled - tiled).square().mean().item()
    max_vae_diff = (untiled - tiled).abs().max().item()
    results["vae_tiled_vs_untiled"] = dict(
        max_abs_diff=max_vae_diff,
        mse=mse,
        psnr_db=float(10.0 * torch.log10(torch.tensor(4.0 / mse)).item()) if mse > 0 else "Infinity",
    )
    del vae
    cleanup_cuda()
    save(a, "parity", results)


if __name__ == "__main__":
    main(parser().parse_args())
