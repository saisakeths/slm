from config.config import SLMBaseConfig

class SLMSConfig(SLMBaseConfig):
    vocab_size = 16384
    d_model = 1024
    n_layers = 22
    n_heads = 12
    n_kv_heads = 4
    intermediate_size = 2816
    dropout = True