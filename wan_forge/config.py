from dataclasses import dataclass


@dataclass(frozen=True)
class WanConfig:
    patch_size: tuple = (1, 2, 2)
    num_attention_heads: int = 12
    attention_head_dim: int = 128
    in_channels: int = 16
    out_channels: int = 16
    text_dim: int = 4096
    freq_dim: int = 256
    ffn_dim: int = 8960
    num_layers: int = 30
    eps: float = 1e-6
    rope_max_seq_len: int = 1024

    @property
    def inner_dim(self):
        return self.num_attention_heads * self.attention_head_dim
