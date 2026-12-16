import math
import torch
from config.config import SLMBaseConfig
import torch.nn as nn
from src.layer_norm import LayerNorm
from src.transformer import TransformerBlock
import torch.nn.functional as F
import logging
from config.logging_config import setup_logging

setup_logging()
logger = logging.getLogger(__spec__.name)

class SLM(nn.Module):
  def __init__(self, config: SLMBaseConfig):
    """
    initializing comple SLM Model

    args: config dataclass

    return: None
    """
    logger.info("initializing SLM model")
    super().__init__()
    self.config = config
    self.transformer = nn.ModuleDict(dict(
        wte = nn.Embedding(config.vocab_size, config.d_model),
        # drop = nn.Dropout(config.dropout) - check it after ******
        layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)]),
        layer_norm_final = LayerNorm(config.d_model, config.bias)
    ))

    self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
    self.transformer.wte.weight = self.lm_head.weight # weight tying

    self.apply(self._init_weights)
    for name, parameter in self.named_parameters():
      if 'c_proj.weight' in name:
        nn.init.normal_(parameter, mean=0.0, std= 0.02/math.sqrt(2*config.n_layers))
    logger.info("Inifialized SLM model")

  def _init_weights(self, module):
    """
    _init_weights initializes random weigths with mean 0 and std as 0.02

    args: module - all submodules defined with nn.Module

    return: None
    """
    # logger.info("SLM:_init_weights: Enter - initializing weight values")
    if isinstance(module, nn.Linear):
      nn.init.normal_(module.weight, mean=0.0, std=0.02)
      if module.bias is not None:
        nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
      nn.init.normal_(module.weight, mean=0.0, std=0.02)
    # logger.info("SLM:_init_weights: Exit - initialized weight values")

  def forward(self, idx, target=None):
    """
    forward block of complete transformer architecture

    args: idx - torch sensor with shape (B, T)
          target - torch sensor used in training phase

    return: logits - torch sensor of raw logits
            loss - cross entropy loss in training phase to update weights
    """
    b, t = idx.shape #b - batch, t - time/context_len
    assert t<=self.config.context_length

    # logger.info("Model vocab:", self.transformer.wte.weight.shape)
    # logger.info("max token id:", idx.max())
    # logger.info("max token id:", idx.min())
    # print("Dataset min token:", train_data.min())

    x = self.transformer.wte(idx)

    for block in self.transformer.layers:
      x = block(x)

    x = self.transformer.layer_norm_final(x)

    if target is not None:
      logits = self.lm_head(x)
      loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), target.view(-1), ignore_index=-1) #work on ignore index as padding must be used****
      return logits, loss

    logits = self.lm_head(x[:, [-1], :])
    return logits, None

  @torch.no_grad()
  def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
    """
    generates limited new tokens depending on temperature, top_k with given tokens(idx)

    args: idx - torch sensor with shape of (B, T)
          max_new_tokens - no. of new output tokens
          temperature - decides the predicting new token
          top_k - pick top k vocabs from logits

    return: idx - torch sensor including new tokens
    """
    for _ in range(max_new_tokens):
      if idx.shape[1]<=self.config.context_length:
        idx_cond = idx
      else:
        idx_cond = idx[:, -self.config.context_length:]

      logits, _ = self(idx_cond)
      logits = logits[:, -1, :]/temperature

      if top_k is not None:
        top_values, top_indices = torch.topk(logits, min(top_k, logits.shape[-1]), dim=-1)
        masked_logits = torch.full_like(logits, float('-inf'))
        masked_logits.scatter_(dim=-1, index=top_indices, src=top_values)
      else:
        masked_logits = logits

      probs = F.softmax(masked_logits, dim=-1)
      # print("probs shape : ", probs.shape)
      idx_next = torch.multinomial(probs, num_samples=1) #think about feature of predicting next token id from logit probs*****

      idx = torch.cat((idx, idx_next), dim=1)

    return idx