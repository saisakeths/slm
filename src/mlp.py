import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, config):
      """
      configure MLP block with given configuration

      args: config dataclass

      return: None
      """
      # declaring silu and swiglu and multiple layers need to be tested.
      super().__init__()
      self.up_layer = nn.Linear(config.n_embd, 4*config.n_embd, bias=config.bias)
      self.gelu = nn.GELU()
      self.c_proj = nn.Linear(4*config.n_embd, config.n_embd, bias=config.bias)
      self.down_dropout = nn.Dropout(config.dropout)

    def forward(self, x):
      """
      neural network layer follows given instruction

      agrs: x - input vector

      return: output vector
      """
      x = self.up_layer(x)
      x = self.gelu(x)
      x = self.c_proj(x)
      x = self.down_dropout(x)
      return x
