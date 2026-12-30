import os
import yaml
import wandb
import socket
import shutil
import random
import argparse
import warnings

import numpy as np

from tqdm import tqdm
from easydict import EasyDict

import torch

from models.diffusion import Diffusion
from utils.log_utils import get_new_work_dir
from utils.runner import train_epoch, val_epoch
from sampling import sampling

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def seed_all(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms = True

def main(is_coding_mode: bool = False) -> str:
    warnings.filterwarnings('ignore', category=UserWarning, message='TypedStorage is deprecated')
    parser = argparse.ArgumentParser()

    conf_path = 'configs/mnist.yml'

    parser.add_argument('--config', type=str, default=conf_path)
    parser.add_argument('--device', type=str, default=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'))
    parser.add_argument('--logdir', type=str, default=f'./logs/mnist_classifier')
    args = parser.parse_args()
    
    config_path = args.config
    device = args.device

    with open(config_path, 'r') as f:
        config = EasyDict(yaml.safe_load(f))

    seed_all(config.train.seed)

    log_dir = get_new_work_dir(args.logdir, '')
    shutil.copytree('./models', os.path.join(log_dir, 'models'))
    ckpt_dir = os.path.join(log_dir, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
    shutil.copyfile(config_path, os.path.join(log_dir, os.path.basename(config_path)))

    if not is_coding_mode:
        wandb.init(project=f"{args.wandb_project}_{args.wandb_name}",
                    entity=args.wandb_user,
                    config=config,
                    group=args.wandb_name,
                    job_type="training",
                    name=args.wandb_name,
                    notes=socket.gethostname(),
                    save_code=True,
                    reinit=True)

    transform=transforms.Compose([
        transforms.ToTensor(),
        # transforms.Normalize((config.dataset.mean,), (config.dataset.std,))
        ])
    
    train_loader = DataLoader(
        datasets.MNIST(config.dataset.path, train=True, transform=transform),
        num_workers=0,
        batch_size=config.train.train_batch_size,
        shuffle=True,
        pin_memory=True
    )
    val_loader = DataLoader(
        datasets.MNIST(config.dataset.path, train=False, transform=transform),
        num_workers=0,
        batch_size=config.train.val_batch_size,
        pin_memory=True,
    )

    model = Diffusion(config.model).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.train.optimizer.lr,
        weight_decay=config.train.optimizer.weight_decay,
        betas=(config.train.optimizer.beta1, config.train.optimizer.beta2)
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        factor=config.train.scheduler.factor,
        patience=config.train.scheduler.patience,
    )

    best_val_loss = float('inf')
    for epoch in tqdm(range(config.train.num_epoches)):
        train_epoch(model, train_loader, optimizer, epoch, device, config)

        if epoch % config.train.val_freq == 0:
            val_loss = val_epoch(model, val_loader, epoch, device)
            scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = os.path.join(ckpt_dir, f'{epoch}.pt')
            torch.save({
                'config': config,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch,
                'avg_val_loss': val_loss,
            }, ckpt_path)
    return ckpt_path



if __name__ == '__main__':
    # main(True)
    sampling(main(False), 'ddpm')