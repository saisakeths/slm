from contextlib import nullcontext
import torch
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from tqdm import tqdm
from config.config_slm_s import SLMSConfig
from src.model import SLM
from scripts.preprocess_data import get_batch
from pathlib import Path
import matplotlib.pyplot as plt
import requests
from dotenv import load_dotenv
from config.logging_config import setup_logging
import logging
import os

setup_logging()
logger = logging.getLogger(__spec__.name)

logger.info("Enter")

def estimate_loss(model, eval_itrs, device_type: str, cntxt, hf_dataset_name):
  out = {}
  model.eval()
  with torch.inference_mode():
    for split in ['train', 'validation']:
      losses = torch.zeros(eval_itrs)
      for itr in range(eval_itrs):
        X, Y = get_batch(split_type=split, hf_dataset_name=hf_dataset_name, context_length=SLMSConfig.context_length, batch_size=SLMSConfig.batch_size, device=device_type)
        with cntxt:
          logits, loss = model(X, Y)
        losses[itr] = loss.item()
      out[split] = losses.mean()
  model.train()
  return out

def main(hf_dataset_name: str, output_dir: str, volume):
  logger.info(f"Entered train.py main function, dataset_name = {hf_dataset_name} and output_dir={output_dir}")
  os.makedirs(output_dir, exist_ok=True)
  load_dotenv()
  ntfy_url = os.getenv('NTFY_URL')

  device = "cuda" if torch.cuda.is_available() else "cpu"
  device_type = 'cuda' if 'cuda' in device else 'cpu'

  dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16'
  ptdtype = {'float32':torch.float32, 'float16':torch.float16, 'bfloat16':torch.bfloat16}[dtype]
  logger.info(f"device: {device} and device_type: {device_type}, data type: {dtype}")

  cntxt = nullcontext() if device_type=='cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

  torch.set_default_device(device)
  torch.manual_seed(42)

  model = SLM(SLMSConfig)

  #hyperparameters
  # context_length = 32
  # batch_size = 32

  max_itrs = 1000 # total iterations for complete training
  eval_itrs = 100 # evaluation output after every eval_itrs epochs during traning

  learning_rate = 1e-4 # learning rate
  warmup_itrs = 100 # linear increase itrs count for learning rate
  min_lr = 5e-4 # minimum learning rate

  grad_accumulation_steps = SLMSConfig.gradient_accumulation_steps # steps before updating the weights of module

  beta1 = 0.9
  beta2 = 0.999
  weight_decay = 0.1
  eps = 1e-8

  optimizer = torch.optim.AdamW(params=model.parameters(), lr=learning_rate, betas=(beta1, beta2), eps=eps, weight_decay=weight_decay)

  scheduler_warmup = LinearLR(optimizer=optimizer, total_iters=warmup_itrs)
  scheduler_decay = CosineAnnealingLR(optimizer=optimizer, T_max=max_itrs-warmup_itrs, eta_min=min_lr)
  scheduler = SequentialLR(optimizer=optimizer, schedulers=[scheduler_warmup, scheduler_decay], milestones=[warmup_itrs]) # milestones is itr count when to switch between schedulers

  scaler = torch.cuda.amp.GradScaler(enabled=(dtype=='float16'))

  # ROOT_PATH = Path(__path__).parent.parent
  best_val_loss = float('inf')
  best_model_params = 'best_model_params_s.pt'

  train_loss = []
  val_loss = []

  model = model.to(device)

  for epoch in tqdm(range(max_itrs)):
    # printing progress of training, and saving best modal params
    if epoch%eval_itrs == 0 and epoch!=0:
      losses = estimate_loss(model, eval_itrs, device_type=device_type, cntxt=cntxt, hf_dataset_name=hf_dataset_name)

      train_loss.append(losses['train'].item())
      val_loss.append(losses['validation'].item())

      logger.debug(f"Epoch : {epoch}, train loss : {losses['train']:.4f}, validation loss : {losses['validation']:.4f}")
      logger.debug(f"The current learning rate : {optimizer.param_groups[0]['lr']:.5f}")

      if best_val_loss > losses['validation']:
        best_val_loss = losses['validation']
        torch.save(model.state_dict(), output_dir+best_model_params)
        if volume is not None: 
          volume.commit()
          logger.info(f"saved best model so far. epoch = {epoch}")
      
      requests.post(
        url=ntfy_url,
        data=f"{(epoch/max_itrs)*100:.2f}% completed",
        headers={"Title": "SLM-S training update"}
      )

    X, y = get_batch('train', hf_dataset_name=hf_dataset_name, context_length=SLMSConfig.context_length, batch_size=SLMSConfig.batch_size, device=device_type)
    X, y = X.to(device), y.to(device)

    with cntxt:
      logits, loss = model(X, y)
      loss = loss/grad_accumulation_steps
    scaler.scale(loss).backward()

    if ((epoch+1)%grad_accumulation_steps == 0) or (epoch+1 == max_itrs):
      scaler.unscale_(optimizer)
      torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

      scaler.step(optimizer)
      scaler.update()

      optimizer.zero_grad()

    scheduler.step()

  requests.post(
    url=ntfy_url,
    data=f"Saved the best model",
    headers={"Title": "SLM-S training update"}
  )

  plt.figure(figsize=(8, 5))
  plt.plot(train_loss, label="Training Loss", color="blue")
  plt.plot(val_loss, label="Validation Loss", color="orange")
  plt.title("Model Training Loss")
  plt.xlabel("Epoch")
  plt.ylabel("Loss")
  plt.legend()
  plt.grid(True)
  plt.savefig(output_dir+"training_plot_s.png", dpi=300, bbox_inches="tight")
  # plt.show()
  plt.close()
  if volume is not None:
    volume.commit()
    logger.info("saved training and validation plot")

if __name__ == '__main__':
  main()