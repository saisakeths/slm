from config.config import SLMBaseConfig

class SLMSConfig(SLMBaseConfig):
    vocab_size = 16384
    context_length = 2048
    batch_size = 256
    gradient_accumulation_steps = 256

    d_model = 1024
    n_layers = 22
    bias = False

    n_heads = 12
    n_kv_heads = 4

    intermediate_size = 2816
    dropout = 0.1