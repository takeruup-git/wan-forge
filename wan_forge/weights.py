import json
from pathlib import Path

import torch
from .config import WanConfig
from .model import WanDiT

# Matches diffusers.WanTransformer3DModel._keep_in_fp32_modules
KEEP_IN_FP32_PATTERNS = ("time_embedder", "scale_shift_table", "norm1", "norm2", "norm3")


def _should_keep_fp32(name: str) -> bool:
    return any(pattern in name for pattern in KEEP_IN_FP32_PATTERNS)


def cast_model_dtype(model: WanDiT, device=None, dtype=torch.bfloat16) -> WanDiT:
    """Move model to device while preserving official FP32 precision on sensitive modules."""
    for name, param in model.named_parameters():
        target_dtype = torch.float32 if _should_keep_fp32(name) else dtype
        param.data = param.data.to(device=device, dtype=target_dtype)
    for name, buf in model.named_buffers():
        if buf.is_floating_point():
            target_dtype = torch.float32 if _should_keep_fp32(name) else dtype
            buf.data = buf.data.to(device=device, dtype=target_dtype)
        elif device is not None:
            buf.data = buf.data.to(device=device)
    return model


def load_model(source="Wan-AI/Wan2.1-T2V-1.3B-Diffusers", device="cpu", dtype=torch.bfloat16):
    from safetensors.torch import load_file
    from huggingface_hub import snapshot_download

    root = Path(source)
    if not root.exists():
        root = Path(snapshot_download(source, allow_patterns=["transformer/*"]))
    if (root / "transformer").is_dir():
        root = root / "transformer"
    index = json.loads((root / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
    tensors = {}
    for name in sorted(set(index.values())):
        shard = load_file(str(root / name))
        if set(shard) != {key for key, file in index.items() if file == name}:
            raise ValueError(f"Checkpoint index mismatch in {name}")
        for key, value in shard.items():
            key = key.replace(".ffn.net.0.proj.", ".ffn.fc1.").replace(".ffn.net.2.", ".ffn.fc2.")
            tensors[key] = value
    with torch.device("meta"):
        model = WanDiT(WanConfig())
    model.load_state_dict(tensors, strict=True, assign=True)
    return cast_model_dtype(model.eval(), device=device, dtype=dtype)
