from torch import nn
from torch.nn import functional as F


class FP32LayerNorm(nn.LayerNorm):
    def forward(self, x):
        weight = self.weight.float() if self.weight is not None else None
        bias = self.bias.float() if self.bias is not None else None
        return F.layer_norm(x.float(), self.normalized_shape, weight, bias, self.eps).to(x.dtype)


class RMSNormAcrossHeads(nn.RMSNorm):
    """Normalize the full projection before splitting into heads."""
