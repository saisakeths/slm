import tiktoken
import os
import numpy as np
from tqdm.auto import tqdm
from download_data import dataset
from config.logging_config import setup_logging
import logging

logger = logging.getLogger(__spec__.name)

logging.info("Entered preprocess_data.py")

encoder = tiktoken.get_encoding("gpt2")

#splitting input into tokens and assigning token ids to each token
def get_token_ids(split_type) -> dict:
  """
  get_token_ids : converts input text into list of token ids

  args : split_type is Dataset in DatasetDict

  return : dictionary containing list of token ids and length of list
  """
  logging.info("Entered get_token_ids function")

  ids = encoder.encode_ordinary(split_type['text'])
  out = {"ids": ids, "len": len(ids)}

  logging.info("Exit get_token_ids function")
  return out

#storing all splits from DatasetDict into disk instead of RAM
if not os.path.exists('train.bin'):
  # print("Creating train.bin...")
  logging.info("Creating bin files from the downloaded dataset")

  tokenized = dataset.map(
      get_token_ids,
      remove_columns=['text'],
      desc="tokenizing the splits",
      num_proc= 8
  )
  
  # print('tokenized dataset type ', type(tokenized))
  for split, dset in tokenized.items():
    logger.info(f"working on {split} dataset")
    arr_len = np.sum(dset['len'])
    filename = split + '.bin'
    dtype = np.uint16
    arr = np.memmap(filename, dtype=dtype, mode='w+', shape=(arr_len,))
    total_batches = 1024

    idx = 0
    for batch_idx in tqdm(range(total_batches), desc=f'writing {filename}'):
      batch = dset.shard(num_shards=total_batches, index=batch_idx, contiguous=True).with_format('numpy')
      arr_batch = np.concatenate(batch['ids'])
      arr[idx:idx+len(arr_batch)] = arr_batch
      idx += len(arr_batch)
      # JFT
      if idx>20000:
        break
    # write into disk
    arr.flush()
  logger.info("Created bin files for training")