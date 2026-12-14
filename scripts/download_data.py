import os
from datasets import load_dataset
from dotenv import load_dotenv
from config.logging_config import setup_logging
import logging

setup_logging()
logger = logging.getLogger(__spec__.name)

def download_data(hf_dataset_path: str, output_dir: str):
    logger.info("Loading HF token from .env")
    load_dotenv() #imports aa key-values from .env

    hf_token = os.getenv('HF_TOKEN')
    # hf_data_cache_path = os.getenv('HF_DATA_DOWNLOAD_CACHE_PATH')
    logger.info("Loaded HF token from .env")

    logger.info(f"loading dataset={hf_dataset_path} from hugging face")
    dataset = load_dataset(
        # "Skylion007/openwebtext",
        # "roneneldan/TinyStories", #JFT
        hf_dataset_path,
        token=hf_token,
        # cache_dir=hf_data_cache_path
    )
    logger.info("loaded dataset from huggin face")
    dataset.save_to_disk(output_dir)
    logger.info(f"saved dataset from {output_dir}")
    return dataset

# if __name__ == "__main__":
#     main()