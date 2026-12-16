from dataclasses import dataclass
from config.config import SLMBaseConfig


@dataclass
class SLMSConfig(SLMBaseConfig):
  vocab_size: int = 50257
  context_length: int = 2048
  batch_size: int = 4
  gradient_accumulation_steps: int = 64

  d_model: int = 1024
  n_layers: int = 22
  bias: bool = True

  n_head: int = 16
  n_kv_heads: int = 4

  intermediate_size: int = 2816
  dropout: float = 0.1