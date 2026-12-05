import pytest
import torch
from wan_forge.model import WanConfig, WanDiT
from wan_forge.rope3d import precompute_rope, rotate
from wan_forge.weights import KEEP_IN_FP32_PATTERNS, cast_model_dtype

torch.set_num_threads(1)


def tiny():
    torch.manual_seed(17)
    return WanDiT(
        WanConfig(
            num_layers=2,
            attention_head_dim=64,
            num_attention_heads=3,
            ffn_dim=224,
            freq_dim=16,
            text_dim=32,
        )
    ).eval()


def test_rotation():
    rope = precompute_rope((2, 2, 3), 128, "cpu")
    x = torch.randn(1, 12, 3, 128)
    torch.testing.assert_close(rotate(x, rope).norm(dim=-1), x.norm(dim=-1))
    with pytest.raises(ValueError):
        precompute_rope((2, 2, 3), 127, "cpu")
    with pytest.raises(ValueError):
        precompute_rope((2000, 2, 3), 128, "cpu", max_seq_len=1024)


def test_cfg():
    model = tiny()
    x = torch.randn(1, 16, 2, 4, 4)
    text = torch.randn(1, 8, 32)
    t = torch.tensor([400])
    torch.testing.assert_close(model.cfg(x, t, text, text, 5), model(x, t, text))


def test_fp32_preserved_modules():
    model = cast_model_dtype(tiny(), device="cpu", dtype=torch.bfloat16)
    for name, param in model.named_parameters():
        if any(pat in name for pat in KEEP_IN_FP32_PATTERNS):
            assert param.dtype == torch.float32, f"{name} should stay FP32, got {param.dtype}"
        else:
            assert param.dtype == torch.bfloat16, f"{name} should be BF16, got {param.dtype}"


@torch.inference_mode()
def test_rung_equivalence_and_cache_boundaries():
    from wan_forge.teacache import TeaCache

    model = tiny()
    x = torch.randn(1, 16, 2, 4, 4)
    t = torch.tensor([400.0])
    c, u = torch.randn(2, 1, 7, 32)
    expected = model.cfg(x, t, c, u, 5)
    model.pack_attention()
    torch.testing.assert_close(model.cfg(x, t, c, u, 5), expected, atol=5e-6, rtol=1e-5)
    kv = model.precompute_cross_kv(torch.cat((c, u)))
    rope = model.precompute_rope(*x.shape[2:])
    torch.testing.assert_close(model.cfg_batched(x, t, kv, rope, 5), expected, atol=5e-6, rtol=1e-5)
    for threshold, computed in [(0, [0, 1, 2]), (0.14, [0, 2])]:
        cache = TeaCache(3, threshold, warmup_steps=1, max_consecutive_skips=1)
        for step in range(3):
            a, b = cache.forward(model, x.repeat(2, 1, 1, 1, 1), t.repeat(2), kv, rope, step).chunk(2)
            torch.testing.assert_close(b + 5 * (a - b), expected, atol=5e-6, rtol=1e-5)
        assert cache.steps_computed == computed
        assert cache.steps_skipped == sorted(set(range(3)) - set(computed))


def test_checkpoint_schema():
    with torch.device("meta"):
        model = WanDiT()
    assert len(model.state_dict()) == 825
    assert model.blocks[29].ffn.fc1.weight.shape == (8960, 1536)


def test_tile_coverage():
    from wan_forge.engine import tiled_vae_decode

    class NearestDecoder:
        def decode(self, z, return_dict):
            video = z.repeat_interleave(4, 2)[:, :, 3:]
            return (video.repeat_interleave(8, 3).repeat_interleave(8, 4),)

    decoder = NearestDecoder()
    z = torch.randn(1, 3, 7, 5, 7)
    expected = decoder.decode(z, False)[0]
    actual = tiled_vae_decode(decoder, z, tile=(4, 3, 4), overlap=(2, 1, 2))
    torch.testing.assert_close(actual, expected)
