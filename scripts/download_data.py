import os
from datasets import load_dataset
from dotenv import load_dotenv

load_dotenv() #imports aa key-values from .env

hf_token = os.getenv('HF_TOKEN')
hf_data_cache_path = os.getenv('HF_DATA_DOWNLOAD_CACHE_PATH')

dataset = load_dataset(
    "Skylion007/openwebtext",
    token=hf_token,
    cache_dir=hf_data_cache_path
)