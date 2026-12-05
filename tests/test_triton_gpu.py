import pytest
import torch
from torch import nn
from torch.nn import functional as F
from wan_forge.fp8_linear import FP8Linear
from wan_forge.kernels import triton_ops as ops
from wan_forge.rope3d import precompute_rope, rotate


@pytest.mark.skipif(not (torch.cuda.is_available() and ops.HAS_TRITON), reason="CUDA Triton required")
def test_kernels_fp32():
    check_kernels_fp32()


@pytest.mark.skipif(not (torch.cuda.is_available() and ops.HAS_TRITON), reason="CUDA Triton required")
def test_kernels_bf16():
    check_kernels_bf16()


@pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9)),
    reason="CUDA sm_89+ required for FP8 _scaled_mm",
)
def test_fp8_linear():
    check_fp8_linear()


@pytest.mark.skipif(not (torch.cuda.is_available() and ops.HAS_TRITON), reason="CUDA Triton required")
def test_kernel_input_validation():
    x = torch.randn(2, 12, 1536, device="cuda", dtype=torch.bfloat16)
    bad_scale = torch.randn(1, 1, 1536, device="cuda")
    shift = torch.randn(2, 1, 1536, device="cuda")
    with pytest.raises(ValueError):
        ops.triton_layernorm_adaln(x, bad_scale, shift)
    odd_x = torch.randn(1, 4, 2, 15, device="cuda", dtype=torch.bfloat16)
    rope = torch.ones(1, 4, 1, 15, device="cuda")
    with pytest.raises(ValueError):
        ops.triton_rope3d(odd_x, rope, rope)


def _run_kernel_suite(dtype: torch.dtype):
    torch.manual_seed(11)
    x = torch.randn(2, 12, 1536, device="cuda", dtype=dtype)
    scale, shift = torch.randn(2, 2, 1, 1536, device="cuda", dtype=torch.float32)
    y = torch.randn_like(x)
    w = torch.randn(1536, device="cuda", dtype=dtype)
    z = x.reshape(2, 12, 12, 128)
    rope = precompute_rope((2, 2, 3), 128, x.device)
    pairs = {
        "adaln": (
            ops.triton_layernorm_adaln(x, scale, shift),
            (F.layer_norm(x.float(), (1536,), eps=1e-6) * (1 + scale) + shift).to(dtype),
        ),
        "rms": (
            ops.triton_rmsnorm(x, w),
            F.rms_norm(x.float(), (1536,), w.float(), 1e-6).to(dtype),
        ),
        "gate": (
            ops.triton_gated_residual_add(x, y, scale),
            (x.float() + y.float() * scale).to(dtype),
        ),
        "rope": (
            ops.triton_rope3d(z, *rope),
            rotate(z.float(), rope).to(dtype),
        ),
    }
    errors = {}
    atol, rtol = (1e-4, 1e-4) if dtype == torch.float32 else (2e-2, 1.5e-2)
    for key, (actual, reference) in pairs.items():
        torch.testing.assert_close(actual.float(), reference.float(), atol=atol, rtol=rtol)
        errors[key] = (actual.float() - reference.float()).abs().max().item()
    return errors


def check_kernels_fp32():
    return _run_kernel_suite(torch.float32)


def check_kernels_bf16():
    return _run_kernel_suite(torch.bfloat16)


def check_fp8_linear():
    if not (torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9)):
        return {"skipped": True, "reason": "Requires CUDA sm_89+"}
    torch.manual_seed(23)
    lin = nn.Linear(1536, 1536, bias=True).cuda().to(torch.bfloat16).eval()
    fp8 = FP8Linear(lin).cuda().eval()
    assert fp8.w_fp8_t.dtype == torch.float8_e4m3fn
    assert fp8.w_fp8_t.stride(0) == 1, "Weight matrix must be column-major for torch._scaled_mm"
    x = torch.randn(2, 64, 1536, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        ref = lin(x).float()
        out = fp8(x).float()
    cos = F.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
    max_abs = (out - ref).abs().max().item()
    assert torch.isfinite(out).all()
    assert cos > 0.99, f"FP8Linear cosine too low: {cos}"
    return {"cosine_sim": cos, "max_abs_diff": max_abs, "sm": list(torch.cuda.get_device_capability())}
