import tiktoken
import os
import numpy as np
from tqdm.auto import tqdm
from download_data import dataset
from config.logging_config import setup_logging
import logging
import torch

setup_logging()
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


def get_batch(split_type: str, context_length:int = 4, batch_size:int = 4, device:str = 'cpu'):
  """
  get_batches : extracts data from split file and creates input and output batches

  args :
         split_type     - is split type of dataset (Train/Validation)
         context_length - is no. of input tokens need to be trained at a time
         batch_size     - is total no. of inputs of given context_length that need to be trained at a time

  return : input and output batches
  """

  logger.debug(f'get_batch(): enter with split_type={split_type}, context_length={context_length}, batch_size={batch_size}, device={device}')
  filename = split_type+'.bin'
  if not os.path.exists(filename):
    raise FileNotFoundError(f"No {filename} file found.")

  dset = np.memmap(filename, dtype=np.uint16, mode='r')

  random_idx = torch.randint(high=len(dset)-context_length, size=(batch_size,))
  ip_batch = []
  op_batch = []
  for idx in random_idx:
    ip_batch.append(torch.from_numpy(dset[idx:idx+context_length].astype(np.int64)))
    op_batch.append(torch.from_numpy(dset[idx+1:idx+context_length+1].astype(np.int64)))
  # op_batch = np.array(op_batch)
  # print("ip_batch shape :", ip_batch.shape)
  # print("op_batch shape :", op_batch.shape)

  input_batch = torch.stack(ip_batch)
  output_batch = torch.stack(op_batch)

  if device=='cuda':
    input_batch, output_batch = input_batch.pin_memory().to(device, non_blocking=True), output_batch.pin_memory().to(device, non_blocking=True)
  else:
    input_batch, output_batch = input_batch.to(device), output_batch.to(device)

  return input_batch, output_batch