import tiktoken
import os
import numpy as np
from tqdm.auto import tqdm
from scripts.download_data import download_data
from config.logging_config import setup_logging
import logging
import torch
import json
from datasets import load_from_disk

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
  # logging.info("Entered get_token_ids function")

  ids = encoder.encode_ordinary(split_type['text'])
  out = {"ids": ids, "len": len(ids)}

  # logging.info("Exit get_token_ids function")
  return out

def write_shard_split(dataset, filename: str, volume, total_batches: int = 1024):
  """
  writes tokens into bin by sharding
  args: dataset - token ids
        filename - name of the file to write data
        volume - modal volume to store file
        total_batches - no of shards
  return: none
  """
  arr_len = np.sum(dataset['len'])
  checkpoint_path = filename + ".checkpoint.json"
  dtype = np.uint16

  if os.path.exists(checkpoint_path):
    with open(checkpoint_path, 'r') as f:
      checkpoint = json.load(f)

    if checkpoint['arr_len']!=arr_len:
      raise RuntimeError("arr len is mismatching")

    completed = set(checkpoint['completed'])
    arr = np.memmap(filename, dtype=dtype, mode='r+', shape=(arr_len,))

    logger.info(f"resuming: {len(completed)}/{total_batches} shards")
  else:
    if os.path.exists(filename):
      raise RuntimeError(f"Don't change existing {filename}. it's already present")
    
    completed = set()
    arr = np.memmap(filename, dtype=dtype, mode='w+', shape=(arr_len,))
    
    checkpoint = {
      'arr_len': int(arr_len),
      'total_batches': int(total_batches),
      'completed': []
    }

    arr.flush()
    with open(checkpoint_path, 'w') as f:
      json.dump(checkpoint, f)

    volume.commit()

  # tokenized = dataset.map(
  #     get_token_ids,
  #     remove_columns=['text'],
  #     desc="tokenizing the splits",
  #     num_proc= 8
  # )

  idx = 0
  for batch_idx in tqdm(range(total_batches), desc=f'writing {filename}'):
    batch = dataset.shard(num_shards=total_batches, index=batch_idx, contiguous=True).with_format('numpy')
    
    batch_len = np.sum(batch['len'])
    if batch_idx in completed:
      batch_idx += batch_len
      continue

    arr_batch = np.concatenate(batch['ids'])
    arr[idx:idx+batch_len] = arr_batch
    idx += batch_len
      
    arr.flush()
    completed.add(batch_idx)
    checkpoint['completed'] = sorted(int(val) for val in completed)

    with open(checkpoint_path+'.tmp', 'w') as f:
      json.dump(checkpoint, f)
      f.flush()
      os.fsync(f.fileno())

    os.replace(checkpoint_path+'.tmp', checkpoint_path)

    if len(completed)%16 == 0:
      if volume is not None:
        volume.commit()

  arr.flush()
  if volume is not None:
    volume.commit()
  del arr

def main(hf_dataset_path: str, output_dir: str='/data', volume=None):
  os.makedirs(output_dir, exist_ok=True)

  # train_path = os.path.join(output_dir, "train.bin")
  train_path = output_dir+"/train.bin"
  # val_path = os.path.join(output_dir, "validation.bin")
  val_path = output_dir+"/validation.bin"
  #storing all splits from DatasetDict into disk instead of RAM
  # if not os.path.exists(train_path):
    # print("Creating train.bin...")
  logging.info("Creating bin files from the downloaded dataset")

  if os.path.exists(os.path.join(output_dir, "dataset_dict.json")):
    logger.info("Loading data from volume")
    dataset = load_from_disk(output_dir)
  else:
    logger.info("Downloading from hf")
    dataset = download_data(hf_dataset_path, output_dir)
    volume.commit()

  tokenized = dataset.map(
      get_token_ids,
      remove_columns=['text'],
      desc="tokenizing the splits",
      num_proc= 8
  )
  
  # print('tokenized dataset type ', type(tokenized))
  for split, dset in tokenized.items():
    logger.info(f"working on {split}.bin dataset")
    # arr_len = np.sum(dset['len'])
    filename = train_path if split=='train' else val_path
    # dtype = np.uint16
    # arr = np.memmap(filename, dtype=dtype, mode='w+', shape=(arr_len,))
    total_batches = 1024
    write_shard_split(dataset=dset, filename=filename, volume=volume, total_batches=total_batches)
    # idx = 0
    # for batch_idx in tqdm(range(total_batches), desc=f'writing {filename}'):
    #   batch = dset.shard(num_shards=total_batches, index=batch_idx, contiguous=True).with_format('numpy')
    #   arr_batch = np.concatenate(batch['ids'])
    #   arr[idx:idx+len(arr_batch)] = arr_batch
    #   idx += len(arr_batch)
    #   # JFT
    #   # if idx>10000:
    #   #   break
    # # write into disk
    # arr.flush()

  logger.info("Created bin files for training")

if __name__ == "__main__":
  main()

def get_batch(split_type: str, hf_dataset_name: str, context_length:int = 4, batch_size:int = 4, device:str = 'cpu'):
  """
  get_batches : extracts data from split file and creates input and output batches

  args :
         split_type     - is split type of dataset (Train/Validation)
         context_length - is no. of input tokens need to be trained at a time
         batch_size     - is total no. of inputs of given context_length that need to be trained at a time

  return : input and output batches
  """

  logger.debug(f'get_batch(): enter with split_type={split_type}, context_length={context_length}, batch_size={batch_size}, device={device}')
  if hf_dataset_name == 'openwebtext':
    filename = f"/data/{hf_dataset_name}/train.bin"
  else:
    filename = "/data/"+split_type+'.bin'
  if not os.path.exists(filename):
    raise FileNotFoundError(f"No {filename} file found.")

  dset = np.memmap(filename, dtype=np.uint16, mode='r')

  len_dset = len(dset)

  if split_type=='train': 
    start_idx = 0
    end_idx = int(0.9998*len_dset)-context_length
  elif split_type=='validation':
    start_idx = int(0.9998*len_dset)
    end_idx = int(0.9999*len_dset)-context_length
  else:
    start_idx = int(0.9999*len_dset)
    end_idx = len_dset-context_length
  random_idx = torch.randint(low=start_idx, high=end_idx, size=(batch_size,))
  # random_idx = torch.randint(high=len(dset)-context_length, size=(batch_size,)) # modified as above because of no validation and test sets in dataset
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