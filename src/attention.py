import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

class CausalSelfAttention(nn.Module):
  def __init__(self, config):
    """
    configure attention block with given config

    args: config dataclass

    return: None
    """
    super().__init__()
    assert config.n_embd % config.n_head == 0, 'n_embd must be divisible by n_head'
    self.n_head = config.n_head
    self.n_embd = config.n_embd
    self.c_attn = nn.Linear(config.n_embd, 3*config.n_embd, bias=config.bias)
    self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

    self.attn_dropout = nn.Dropout(config.dropout)
    self.resid_dropout = nn.Dropout(config.dropout)

    self.flash = hasattr(F, "scaled_dot_product_attention")
    if not self.flash:
      print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
      self.register_buffer('bias', torch.tril(torch.ones(config.block_size, config.block_size)).view(1, 1, config.block_size, config.block_size))

  def forward(self, x):
    """
    forward pass of attention block

    args: x - output vector from previous transformer block/input embedding vector

    return: output vector (contains more contextual meaning than given input vector)
            after applying attention block
    """

    #B-batch_size/block_size, T-time/context_length, C-channel/embedding dimension
    B, T, C = x.shape
    q, k, v = self.c_attn(x).split(self.n_embd, dim=2)

    q = q.view(B, T, self.n_head, C//self.n_head).transpose(1, 2)
    k = k.view(B, T, self.n_head, C//self.n_head).transpose(1, 2)
    v = v.view(B, T, self.n_head, C//self.n_head).transpose(1, 2)

    if self.flash:
      output = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_dropout.p if self.training else 0.0, is_causal=True)
    else:
      attn = (q @ k.transpose(-2, -1))/np.sqrt(k.shape[-1])
      attn = attn.masked_fill(self.bias[:, :, :T, :T]==0, float('-inf'))
      attn = self.attn_dropout(attn)
      output = attn @ v

    output = output.transpose(1, 2)
    output = output.contiguous().view(B, T, C)
    output = self.resid_dropout(self.c_proj(output))

    return output
