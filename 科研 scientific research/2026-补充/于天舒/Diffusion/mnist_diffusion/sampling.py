import os
import sys
import yaml
import time
import random
import pickle
import numpy as np

import torch
from torch import Tensor
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from glob import glob
from tqdm import tqdm
from easydict import EasyDict

from models.diffusion import Diffusion

__all__ = [
    'sampling'
]

def get_new_work_dir(root: str, config_name: str) -> str:
    fn = time.strftime('%Y_%m_%d__%H_%M_%S', time.localtime())
    if config_name.startswith('/'):
        log_dir = root + config_name + '-' + fn
    else:
        log_dir = root + '-'  + config_name + '-' + fn
    os.makedirs(log_dir)
    return log_dir
        
def seed_all(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms = True
        
def sampling(ckpt_path: str, method: str | None = None, device: str | None = None) -> str:
    if device:
        device = torch.device(device)
        ckpt = torch.load(ckpt_path, map_location=device)
    else:
        ckpt = torch.load(ckpt_path)

    config_path = glob(os.path.join(os.path.dirname(os.path.dirname(ckpt_path)), '*.yml'))[0]
    with open(config_path, 'r') as f:
        config = EasyDict(yaml.safe_load(f))
    seed_all(config.train.seed)

    if method is None:
        method = config.model.sampling.method
    if device is None:
        device = torch.device(config.model.device)

    output_dir = get_new_work_dir(os.path.dirname(os.path.dirname(ckpt_path)), f'/{method}_sample')

    transform=transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    test_loader = DataLoader(
        datasets.MNIST(config.dataset, train=False, transform=transform),
        num_workers=0,
        # batch_size=config.train.batch_size,
        batch_size=32,
        pin_memory=True,
    )
    model = Diffusion(config.diffusion, config.model).to(device)
    model.device = device
    model.load_state_dict(ckpt['model'])
    
    results, labels = [], []
    pbar = tqdm(test_loader, dynamic_ncols=True)
    for i, data in enumerate(pbar):
        data_shape = data[0].shape
        label: Tensor = data[1]
        results.append(model.sampling(data_shape, label.to(device), method).detach().cpu().numpy())
        labels.extend(label.tolist())

        with open(os.path.join(output_dir, 'samples_%d.pkl' % i), 'wb') as f:
            pickle.dump(np.concatenate(results), f)
        with open(os.path.join(output_dir, 'labels_%d.pkl' % i), 'wb') as f:
            pickle.dump(labels, f)

    for temp_file in os.listdir(output_dir):
        os.remove(os.path.join(output_dir, temp_file))

    samples_path = os.path.join(output_dir, 'samples_all.pkl')
    with open(samples_path, 'wb') as f:
        pickle.dump(np.concatenate(results), f)
    with open(os.path.join(output_dir, 'labels_all.pkl'), 'wb') as f:
        pickle.dump(labels, f)

    return samples_path
        
if __name__ == '__main__':
    torch.multiprocessing.set_start_method('spawn') 


    model_path = 'logs/karas/karas---2024_11_07__00_54_45/checkpoints/ckpt.pt'

    device = 4

    # print(model_path, method, device)
    sampling(model_path, 'ode', device)

