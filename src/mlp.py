import torch
import torch.nn as nn
from config.config_slm_s import SLMSConfig

class MLP(nn.Module):
    def __init__(self, config):
      """
      configure MLP block with given configuration

      args: config dataclass

      return: None
      """
      # declaring silu and swiglu and multiple layers need to be tested.
      super().__init__()
      # self.up_layer = nn.Linear(config.d_model, 4*config.d_model, bias=config.bias)
      self.up_layer = nn.Linear(config.d_model, config.intermediate_size, bias=config.bias)
      self.gate_layer = nn.Linear(config.d_model, config.intermediate_size, bias=config.bias)
      self.silu = nn.SiLU()
      self.c_proj = nn.Linear(config.intermediate_size, config.d_model, bias=config.bias)
      self.down_dropout = nn.Dropout(config.dropout)

    def forward(self, x):
      """
      neural network layer follows given instruction

      agrs: x - input vector

      return: output vector
      """
      up = self.up_layer(x)
      gate = self.silu(self.gate_layer(x))
      x = gate*up
      x = self.c_proj(x)
      x = self.down_dropout(x)
      return x
