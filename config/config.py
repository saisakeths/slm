from dataclasses import dataclass
from typing import Optional

@dataclass
class SLMBaseConfig:
    # Vocabulary & Context
    vocab_size: int          # Size of tokenizer vocabulary
    context_length: int         # Maximum context window length
    batch_size: int             # Batch size to pass in single epoch
    gradient_accumulation_steps: int # After these steps update the weights of model
    
    # Core Transformer Dimensions
    d_model: int               # Hidden embedding dimension (n_embd)
    n_layers: int              # Number of transformer blocks
    bias: bool = False         # Bias for the model
    
    # Attention Mechanism (Grouped-Query Attention / GQA)
    n_heads: int                # Number of query (Q) heads
    n_kv_heads: Optional[int]   # Number of key/value (KV) heads (None = standard MHA)

    # Feed-Forward Network (SwiGLU / MLP)
    intermediate_size: int    # Hidden size of the MLP (often ~2.6x to 4x d_model)
    
    # Normalization & Regularization
    norm_eps: float = 1e-6            # Epsilon for RMSNorm or LayerNorm
    dropout: float = 0.0             # Dropout rate (usually 0.0 for modern pretraining)
    
    # Positional Embeddings & Weights
    rope_theta: float = 10000.0      # Base frequency for RoPE (Rotary Position Embeddings)
    tie_word_embeddings: bool = True # Share weights between input embeddings and output head

    def __post_init__(self):
        # Set default KV heads to match Query heads if not specified
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads
            
        # Validation checks to catch dimension mismatches early
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
        assert self.n_heads % self.n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
