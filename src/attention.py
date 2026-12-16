import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from src.rope import RotaryEmbedding
from config.config_slm_s import SLMSConfig

class CausalSelfAttention(nn.Module):
  def __init__(self, config: SLMSConfig):
    """
    configure attention block with given config

    args: config dataclass

    return: None
    """
    super().__init__()
    assert config.d_model % config.n_head == 0, 'd_model must be divisible by n_head'
    self.n_head = config.n_head
    self.d_model = config.d_model
    head_dim = config.d_model // config.n_head
    self.c_attn = nn.Linear(config.d_model, 3*config.d_model, bias=config.bias)
    self.c_proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)

    self.attn_dropout = nn.Dropout(config.dropout)
    self.resid_dropout = nn.Dropout(config.dropout)

    max_seq_len = config.context_length
    theta = config.rope_theta
    self.rotary = RotaryEmbedding(head_dim, max_seq_len, theta)

    self.flash = hasattr(F, "scaled_dot_product_attention")
    if not self.flash:
      print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
      self.register_buffer('bias', torch.tril(torch.ones(max_seq_len, max_seq_len)).view(1, 1, max_seq_len, max_seq_len))

  def forward(self, x):
    """
    forward pass of attention block

    args: x - output vector from previous transformer block/input embedding vector

    return: output vector (contains more contextual meaning than given input vector)
            after applying attention block
    """

    #B-batch_size/block_size, T-time/context_length, C-channel/embedding dimension
    B, T, C = x.shape
    q, k, v = self.c_attn(x).split(self.d_model, dim=2)

    # (B, T, n_head, head_dim) for RoPE backends
    q = q.view(B, T, self.n_head, C // self.n_head)
    k = k.view(B, T, self.n_head, C // self.n_head)
    v = v.view(B, T, self.n_head, C // self.n_head)

    q, k = self.rotary(q, k)

    # (B, n_head, T, head_dim) for attention
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)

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
