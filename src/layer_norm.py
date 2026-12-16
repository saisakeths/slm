import torch
import torch.nn as nn
import torch.nn.functional as F

class LayerNorm(nn.Module):
  def __init__(self, ndims, bias):
    """
    create 2 trainable layers wegiths and bia

    args: ndims - dimension of embedding vector of a token
          bias  - boolean parameter to add bias or not

    return: None
    """
    super().__init__()
    self.weight = nn.Parameter(torch.ones(ndims))
    if bias:
      self.bias = nn.Parameter(torch.zeros(ndims))
    else:
      self.bias = None

  def forward(self, x):
    """
    applies RMS weighted norm to given input

    args: x - output vector from previous transformer block/input embedding vector

    return: output vector after applying RMS weighted norm
    """
    torch.cuda.synchronize()
    return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)