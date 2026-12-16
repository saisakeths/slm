from src.attention import CausalSelfAttention
from src.layer_norm import LayerNorm
from src.mlp import MLP
import torch.nn as nn

class TransformerBlock(nn.Module):
  def __init__(self, config):
    """
    configures single transformer block

    args: config dataclass

    return: None
    """
    super().__init__()
    self.layer_norm1 = LayerNorm(config.d_model, config.bias)
    self.attn = CausalSelfAttention(config)
    self.layer_norm2 = LayerNorm(config.d_model, config.bias)
    self.ffn = MLP(config)

  def forward(self, x):
    """
    forward phase of single transformer block

    args: x - input vector

    return: output vector
    """
    x = x + self.attn(self.layer_norm1(x))
    x = x + self.ffn(self.layer_norm2(x))
    return x