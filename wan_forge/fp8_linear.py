import torch
from torch import nn

from .weights import cast_model_dtype


def quantize_tensor(x):
    scale = (x.detach().abs().amax().float() / 448.0).clamp_min(1e-12)
    return (x.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn), scale


class FP8Linear(nn.Module):
    def __init__(self, linear: nn.Linear):
        super().__init__()
        out_features, in_features = linear.weight.shape
        if out_features % 16 != 0 or in_features % 16 != 0:
            raise ValueError(f"FP8Linear requires dimensions divisible by 16, got {(out_features, in_features)}")
        w, scale = quantize_tensor(linear.weight)
        # torch._scaled_mm requires row-major A and column-major B (B.t() of contiguous (N, K))
        self.register_buffer("w_fp8_t", w.contiguous().t())
        self.register_buffer("w_scale", scale)
        self.register_buffer("bias", linear.bias.detach().to(torch.bfloat16) if linear.bias is not None else None)

    def forward(self, x):
        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        if x_2d.shape[0] % 16 != 0:
            raise ValueError(f"FP8Linear requires batch*seq divisible by 16, got {x_2d.shape[0]}")
        a, scale = quantize_tensor(x_2d)
        y = torch._scaled_mm(
            a,
            self.w_fp8_t,
            scale_a=scale,
            scale_b=self.w_scale,
            out_dtype=torch.bfloat16,
        )
        if isinstance(y, tuple):
            y = y[0]
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*x.shape[:-1], -1)


def enable_fp8(model, strict: bool = False):
    device = model.patch_embedding.weight.device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) < (8, 9):
        if strict:
            cap = torch.cuda.get_device_capability(device) if device.type == "cuda" else None
            raise RuntimeError(f"FP8 Tensor Core _scaled_mm requires CUDA sm_89+, got device={device} cap={cap}")
        cast_model_dtype(model, device=device, dtype=torch.bfloat16)
        model.quant_backend = "bf16_fallback"
        model.fp8_linear_count = 0
        return
    count = 0
    for b in model.blocks:
        for module, key in (
            (b.attn1, "to_qkv"),
            (b.attn1.to_out, "0"),
            (b.attn2, "to_q"),
            (b.attn2.to_out, "0"),
            (b.ffn, "fc1"),
            (b.ffn, "fc2"),
        ):
            setattr(module, key, FP8Linear(getattr(module, key)))
            count += 1
    model.quant_backend = "fp8_scaled_mm"
    model.fp8_linear_count = count
