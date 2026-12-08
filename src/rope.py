import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
  def __init__(self, head_dim: int, max_seq_len: int = 2048, theta: float = 10000.0):
      """
      initializing rope class and caching sin and cos values
      args: head_dim - head dimension
            max_seq_len - context length
            theta - parameter to rotate embeddings
      return: none
      """
      super().__init__()

      assert head_dim % 2 == 0

      self.head_dim = head_dim
      self.max_seq_len = max_seq_len

      # Calculate inverse frequencies
      inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32)/ head_dim))

      self.register_buffer("inv_freq", inv_freq, persistent=False)

      # Precompute frequencies
      positions = torch.arange(max_seq_len, dtype=torch.float32)

      freqs = torch.outer(positions, inv_freq)

      self.register_buffer("cos_cached", freqs.cos(), persistent=False)
      self.register_buffer("sin_cached", freqs.sin(), persistent=False)

  def rotate_half(self, x):
      """
      rotates half of the tensor
      args: x - input tensor
      return: half rotated tensor
      """
      x1 = x[..., :self.head_dim // 2]
      x2 = x[..., self.head_dim // 2:]

      return torch.cat((-x2, x1), dim=-1)

  def apply_rope(self, x, position_ids):
      """
      applies rope to given tensor
      args: x - input tensor
            position_ids - tensor list of postion ids
      return: rope(x)
      """
      # Retrieve cos and sin for positions
      cos = self.cos_cached[position_ids]
      sin = self.sin_cached[position_ids]

      # Support [T] and [B, T] position IDs
      if position_ids.ndim == 1:
          cos = cos[None, :, None, :]
          sin = sin[None, :, None, :]
      else:
          cos = cos[:, :, None, :]
          sin = sin[:, :, None, :]

      cos = cos.to(dtype=x.dtype)
      sin = sin.to(dtype=x.dtype)

      # Split-half RoPE
      rotated = self.rotate_half(x)

      return (x*torch.cat((cos, cos), dim=-1)+rotated*torch.cat((sin, sin), dim=-1))

  def forward(self, q, k, position_ids=None):
      """
      applies rope to both q and k vector
      args: q - query vector
            v - value vector
      return: q, v with rope embeddings
      """
      if position_ids is None:
          seq_len = q.shape[1]
          position_ids = torch.arange(seq_len, device=q.device)

      position_ids = position_ids.to(device=self.cos_cached.device, dtype=torch.long)

      q = self.apply_rope(q, position_ids)
      k = self.apply_rope(k, position_ids)

      return q, k


# import importlib.util
# from pathlib import Path

# import torch
# import torch.nn as nn

# _APPLY_ROTARY_EMB = None
# _TorchTuneRoPE = None
# _BACKEND = None


# def _load_torchtune_rope_class():
#   """Load RotaryPositionalEmbeddings, bypassing broken package __init__ if needed."""
#   try:
#     from torchtune.modules import RotaryPositionalEmbeddings
#     return RotaryPositionalEmbeddings
#   except Exception:
#     pass

#   # Package __init__ can fail on torchao mismatches; load the module file directly.
#   candidates = []
#   try:
#     from site import getsitepackages, getusersitepackages
#     candidates.extend(Path(root) / "torchtune" / "modules" / "position_embeddings.py"
#                       for root in list(getsitepackages()) + [getusersitepackages()])
#   except Exception:
#     pass
#   # Common local venv layout relative to this repo
#   candidates.append(
#     Path(__file__).resolve().parents[1] / ".venv" / "lib" / "site-packages"
#     / "torchtune" / "modules" / "position_embeddings.py"
#   )

#   path = next((p for p in candidates if p.is_file()), None)
#   if path is None:
#     raise ImportError(
#       "torchtune is not installed. Install with `pip install torchtune torchao`."
#     )

#   spec = importlib.util.spec_from_file_location(
#     "torchtune_modules_position_embeddings", path
#   )
#   module = importlib.util.module_from_spec(spec)
#   assert spec.loader is not None
#   spec.loader.exec_module(module)
#   return module.RotaryPositionalEmbeddings


# try:
#   _APPLY_ROTARY_EMB = importlib.import_module(
#     "flash_attn.layers.rotary"
#   ).apply_rotary_emb
#   _BACKEND = "flash_attn"
# except ImportError:
#   try:
#     _TorchTuneRoPE = _load_torchtune_rope_class()
#     _BACKEND = "torchtune"
#   except ImportError as exc:
#     raise ImportError(
#       "No RoPE backend available. Install torchtune (`pip install torchtune torchao`) "
#       "or flash-attn for fused apply_rotary_emb."
#     ) from exc


# def _build_cos_sin_cache(dim: int, max_seq_len: int, theta: float, device=None):
#   """Precompute cos/sin tables with shape (max_seq_len, dim // 2)."""
#   inv_freq = 1.0 / (
#     theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim)
#   )
#   t = torch.arange(max_seq_len, device=device, dtype=torch.float32)
#   freqs = torch.outer(t, inv_freq)
#   return freqs.cos(), freqs.sin()


# class RotaryEmbedding(nn.Module):
#   """
#   Backend-aware RoPE wrapper.

#   Prefers flash-attn fused apply_rotary_emb when available; otherwise uses
#   torchtune.modules.RotaryPositionalEmbeddings.

#   Input/output layout: (B, T, n_head, head_dim)
#   """

#   def __init__(self, dim: int, max_seq_len: int, theta: float = 10000.0):
#     super().__init__()
#     assert dim % 2 == 0, "RoPE head dimension must be even"
#     self.dim = dim
#     self.max_seq_len = max_seq_len
#     self.theta = theta
#     self.backend = _BACKEND

#     if self.backend == "flash_attn":
#       cos, sin = _build_cos_sin_cache(dim, max_seq_len, theta)
#       self.register_buffer("cos_cached", cos, persistent=False)
#       self.register_buffer("sin_cached", sin, persistent=False)
#       self._rope = None
#     else:
#       self._rope = _TorchTuneRoPE(dim=dim, max_seq_len=max_seq_len, base=int(theta))

#   def forward(self, q: torch.Tensor, k: torch.Tensor):
#     """
#     Apply RoPE to q and k.

#     args:
#       q, k - tensors with shape (B, T, n_head, head_dim)

#     return: rotated (q, k) with the same shape
#     """
#     if self.backend == "flash_attn":
#       seq_len = q.shape[1]
#       if seq_len > self.cos_cached.shape[0]:
#         cos, sin = _build_cos_sin_cache(self.dim, seq_len, self.theta, device=q.device)
#         self.register_buffer("cos_cached", cos, persistent=False)
#         self.register_buffer("sin_cached", sin, persistent=False)
#       cos = self.cos_cached[:seq_len].to(dtype=q.dtype)
#       sin = self.sin_cached[:seq_len].to(dtype=q.dtype)
#       q = _APPLY_ROTARY_EMB(q, cos, sin, interleaved=False)
#       k = _APPLY_ROTARY_EMB(k, cos, sin, interleaved=False)
#       return q, k

#     return self._rope(q), self._rope(k)
