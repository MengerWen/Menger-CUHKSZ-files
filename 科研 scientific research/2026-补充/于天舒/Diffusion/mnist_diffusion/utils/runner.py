import torch
import wandb

from torch import Tensor
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from tqdm import tqdm
from models.diffusion import Diffusion
from torch.nn.utils import clip_grad_norm_

__all__ = [
    'train_epoch',
    'val_epoch'
]

def train_epoch(
        model: Diffusion,
        train_loader: DataLoader,
        optimizer: Optimizer,
        epoch: int,
        device: torch.device,
    ) -> bool:
    model.train()
    pbar = tqdm(train_loader, leave=False, dynamic_ncols=True)
    for i, batch in enumerate(pbar):
        optimizer.zero_grad()
        loss_dict: dict[str, Tensor] = model.get_loss(map(lambda x: x.to(device), batch))[0]
        loss = loss_dict['total']
        
        loss.backward()
        orig_grad_norm = clip_grad_norm_(model.parameters(), 20.0)
        if ((not orig_grad_norm.isnan()) and orig_grad_norm < 100.0) or epoch == 0:
            optimizer.step()

        lr = "{:.4e}".format(optimizer.param_groups[0]['lr'])
        train_loss = str(round(loss.item(), 7)).ljust(8)
        pbar.set_description(f'Training loss: {train_loss} lr: {lr}')

        try:
            wandb.log({
                'train/lr': optimizer.param_groups[0]['lr'],
                'train/grad_norm': orig_grad_norm,
                'custom_step': epoch
            } | {f'train/{k}': v.item() for k, v in loss_dict.items()})
        except:
            pass
    return float(lr) < 5e-7

def val_epoch(
        model: Diffusion,
        val_loader: DataLoader,
        epoch: int,
        device: torch.device
    ) -> float:
    sum_loss, sum_n = 0, 0
    model.eval()
    with torch.no_grad():
        for batch in tqdm(val_loader, desc='Validation', leave=False, dynamic_ncols=True):
            loss_dict, batch_size = model.get_loss(map(lambda x: x.to(device), batch))
            sum_loss += loss_dict['score'].item() * batch_size
            sum_n += batch_size

    avg_loss = sum_loss / sum_n

    try:
        wandb.log({
            'val/loss': avg_loss,
            'custom_step': epoch
        })
    except:
        pass

    return avg_loss