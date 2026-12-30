import gc
import os
import sys
import time
import yaml
import wandb
import socket
import shutil
import random
import pynvml
import warnings
import numpy as np
from tqdm import tqdm
from typing import Tuple, List

from easydict import EasyDict
from itertools import product

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from sampling import sampling
from utils.runner import train_epoch, val_epoch

from models.diffusion import Diffusion

def seed_all(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms = True

def grid_search(param_grid: dict) -> List[dict]:
    keys, values = param_grid.keys(), param_grid.values()
    return [dict(zip(keys, combination)) for combination in product(*values)]

def train_sample(
        conf_path: str,
        is_coding_mode: bool = False
    ) -> str:
    with open(conf_path, 'r') as f:
        config = EasyDict(yaml.safe_load(f))

    device = torch.device(config.model.device)

    seed_all(config.train.seed)
    log_dir = '/'.join(conf_path.split('/')[:-1])
    ckpt_dir = os.path.join(log_dir, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
        
    print('Loading dataset')

    transform=transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    train_loader = DataLoader(
        datasets.MNIST(config.dataset, train=True, transform=transform, download=True),
        num_workers=0,
        batch_size=config.train.batch_size,
        shuffle=True,
        pin_memory=True
    )
    val_loader = DataLoader(
        datasets.MNIST(config.dataset, train=False, transform=transform, download=True),
        num_workers=0,
        batch_size=config.train.batch_size,
        pin_memory=True,
    )

    model = Diffusion(config.diffusion, config.model).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
        weight_decay=0,
        betas=(0.95, 0.999)
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        factor=0.6,
        patience=10,
    )

    best_val_loss = float('inf')
    print("Training start!!!")

    for epoch in tqdm(range(config.train.num_epoches), dynamic_ncols=True):
        is_convergent = train_epoch(model, train_loader, optimizer, epoch, device)

        if epoch % config.train.val_freq == 0:
            val_loss = val_epoch(model, val_loader, epoch, device)
            scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = os.path.join(ckpt_dir, f'ckpt.pt')
            torch.save({
                'config': config,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch,
                'avg_val_loss': val_loss,
            }, ckpt_path)

        if is_convergent:
            print('Model converges! Early stopping!')
            break

        if val_loss > 0.5 and os.path.exists(ckpt_path) and epoch > 2:
            model.load_state_dict(torch.load(ckpt_path)['model'])
            print('Training failed. Loading model histroy!')
    del model
    torch.cuda.empty_cache()
    gc.collect()

    sampling(ckpt_path, method='ode', device=device)
    return ckpt_path

def get_arg(
        model: str,
        is_coding_mode: bool = False,
        save_path: str = 'logs',
        diffusion: str = 'vp'
    ) -> Tuple[str, bool]:
    assert diffusion in ['vp', 've']

    yml = {
        'train': {
            'seed': 42,
            'batch_size': 256,
            'num_epoches': 1000,
            'val_freq': 1
        },
        'dataset': './data'
    }

    yml['diffusion'] = {
        't_eps': 1e-3,
        'sigma_min': 0.1,
        'sigma_max': 20.0,
        'matching': 'noise'
    }

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

    yml['model'] = {
        'device': device,
        'diffusion': diffusion,
        'model': model,
        'sampling': {'method': 'ode'},
    }
    
    save_folder = 'temp' if is_coding_mode else model
        
    yml['project'] = save_folder

    save_folder = save_folder + '---' + \
        time.strftime('%Y_%m_%d__%H_%M_%S', time.localtime())
    if is_coding_mode:
        save_folder = os.path.join(save_path, save_folder)
    else:
        save_folder = os.path.join(save_path, model, save_folder)
    os.makedirs(save_folder)
    save_yml = os.path.join(save_folder, 'config.yml')
    with open(save_yml, 'w') as yaml_file:
        yaml.dump(yml, yaml_file, sort_keys=False)

    return save_yml, is_coding_mode



if __name__ == '__main__':
    is_coding_mode = sys.gettrace() is not None

    device = 5

    model = 'karas'
    train_sample(*get_arg(model, is_coding_mode))

