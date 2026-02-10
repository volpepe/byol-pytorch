import math
import os
from glob import glob

import cv2
import numpy as np
import torch
import torch.multiprocessing as mp
import torchvision.transforms.v2 as T
from PIL import Image
from torch.nn import Sequential
from torch.optim.adam import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, LRScheduler
from torch.optim.optimizer import Optimizer
from torch.utils.data import DataLoader, Dataset
from torchvision import models

from byol_pytorch import BYOLTrainer

# Set multiprocessing start method to 'spawn' to enable CUDA with multiprocessing
try:
    mp.set_start_method('spawn', force=True)
except RuntimeError:
    pass  # Already set


class BYOLLRScheduler(LRScheduler):
    def __init__(self, optimizer: Optimizer, 
                 last_epoch=-1, 
                 warmup_steps: int = 0,
                 total_steps: int = 1000,
                 batch_size: int = 1024,
                 eta_min: float = 1e-10):
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.batch_size = batch_size
        self.linear_warmup_scheduler = [np.linspace(
            group['lr'],
            group['lr'] * self.batch_size / 256,
            self.warmup_steps
        ) for group in optimizer.param_groups]
        self.cosine_lr_scheduler = CosineAnnealingLR(
            optimizer, self.total_steps - self.warmup_steps + 1,
            eta_min=eta_min
        )
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        lrs = []
        for g_idx, base_lr in enumerate(self.base_lrs):  # per param group
            if self.last_epoch < self.warmup_steps:
                lrs.append(self.linear_warmup_scheduler[g_idx][self.last_epoch])
            if self.last_epoch == self.warmup_steps - 1:
                self.cosine_lr_scheduler.base_lrs = lrs
            if self.last_epoch >= self.warmup_steps:
                self.cosine_lr_scheduler.step()
                lrs = self.cosine_lr_scheduler.get_last_lr()
        return lrs


augmentation_transforms_1 = T.Compose([
    T.RandomResizedCrop((224, 224), scale=(0.08, 1.),
                        ratio=(3/4, 4/3), interpolation=T.InterpolationMode.BICUBIC),
    T.RandomHorizontalFlip(p=0.5),
    T.RandomVerticalFlip(p=0.5),    # Added by us
    T.RandomApply(
        torch.nn.ModuleList([T.ColorJitter(0.4, 0.4, 0.2, 0.1)]),
        p=0.8
    ),
    T.RandomGrayscale(p=0.2),
    T.RandomApply(
        torch.nn.ModuleList([T.GaussianBlur((23, 23), sigma=(0.1, 2.0))]),
        p=1.0
    ),
    T.RandomSolarize(threshold=128, p=0.0)
])

augmentation_transforms_2 = T.Compose([
    T.RandomResizedCrop((224, 224), scale=(0.08, 1.),
                        ratio=(3/4, 4/3), interpolation=T.InterpolationMode.BICUBIC),
    T.RandomHorizontalFlip(p=0.5),
    T.RandomVerticalFlip(p=0.5),    # Added by us
    T.RandomApply(
        torch.nn.ModuleList([T.ColorJitter(0.4, 0.4, 0.2, 0.1)]),
        p=0.8
    ),
    T.RandomGrayscale(p=0.2),
    T.RandomApply(
        torch.nn.ModuleList([T.GaussianBlur((23, 23), sigma=(0.1, 2.0))]),
        p=0.1
    ),
    T.RandomSolarize(threshold=128, p=0.2)
])

evaluation_transforms = T.Compose([
    T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
    T.CenterCrop((224, 224))
])

to_tensor_transform = T.Compose([
    T.ToImage(),
    T.ToDtype(torch.uint8),
])

def get_to_net_transforms(net_dtype):
    to_net_transforms = T.Compose([
        T.ToDtype(net_dtype, scale=True),
        T.Normalize(
            mean = [0.485, 0.456, 0.406],
            std  = [0.229, 0.224, 0.225]
        )
    ])
    return to_net_transforms

class DummyDataset(Dataset):
    def __init__(self, folder, interm_transform_1, interm_transform_2, 
                 dtype=torch.float32, device='cpu'):
        super().__init__()
        self.image_paths = glob(os.path.join(folder, f'frame_overhead_*_c*.jpg'))  # Crops
        self.to_tensor_transform = to_tensor_transform
        self.interm_transform = interm_transform_1
        self.interm_transform_2 = interm_transform_2
        self.dtype = dtype
        self.device = device
        self.to_net_transforms = None
        self.full_transform_1 = None
        self.full_transform_2 = None
        self._worker_id = None
    
    def _init_transforms(self):
        """Lazy initialization of GPU transforms for each worker process."""
        current_worker = torch.utils.data.get_worker_info()
        worker_id = current_worker.id if current_worker is not None else None
        # Only initialize once per worker
        if self._worker_id != worker_id:
            self._worker_id = worker_id
            self.to_net_transforms = get_to_net_transforms(self.dtype)
            self.full_transform_1 = T.Compose([
                self.interm_transform,
                self.to_net_transforms
            ]).to(self.device)
            self.full_transform_2 = T.Compose([
                self.interm_transform_2,
                self.to_net_transforms
            ]).to(self.device)
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Lazy-initialize transforms on first access in each worker
        if self.full_transform_1 is None:
            self._init_transforms()
        img = Image.open(self.image_paths[idx])
        img = self.to_tensor_transform(img)
        img = img.to(self.device)
        img_1, img_2 = self.full_transform_1(img), \
                       self.full_transform_2(img)
        return (img_1, img_2)

### TESTS ###

def test_lr_scheduler():
    batch_size = 1024
    dataset_size = 50000
    warmup_epochs = 10
    total_epochs = 100

    opt = Adam([torch.randn(2, requires_grad=True)], lr=0.2)
    scheduler = BYOLLRScheduler(opt, 
                                warmup_steps=int(dataset_size*warmup_epochs/batch_size), 
                                total_steps=int(dataset_size*total_epochs/batch_size), 
                                batch_size=batch_size)
    for i in range(0, int(dataset_size*total_epochs/batch_size)):
        scheduler.step()
        print(f'Step {i}: LR = {scheduler.get_last_lr()}')

def test_augmentations():
    dataset = DummyDataset('/mnt/e/EsselungaDataCollection/fake/2/2026/1/21/frames/9719')
    batch_size = 256
    dataset_size = len(dataset)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    total_epochs = 10
    dummy_dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=8,
        persistent_workers=True,
        prefetch_factor=2
    )
    model = models.efficientnet_b0(pretrained=True)
    # Remove classifier
    model = Sequential(
        model.features,
        model.avgpool
    )
    # Put on device
    model = model.to(device)
    # Try to compile
    try:
        model.compile()
        print('Model compiled successfully')
    except Exception as e:
        print(f'Model compilation failed, running without compilation: {e}')

    # Perform transforms on device
    transf_1 = augmentation_transforms_1.to(device)
    transf_2 = augmentation_transforms_2.to(device)
    transf_training = T.Compose([
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(
            mean = [0.485, 0.456, 0.406],
            std  = [0.229, 0.224, 0.225]
        ),
    ]).to(device)
    for epoch in range(total_epochs):
        for batch in dummy_dataloader:
            print(batch.shape, batch.dtype, batch.device)
            batch = batch.to(device)
            print(batch[0])
            img_1 = transf_1(batch)
            img_2 = transf_2(batch)
            img_show_1 = (img_1[0].cpu().permute(1, 2, 0).numpy())
            img_show_2 = (img_2[0].cpu().permute(1, 2, 0).numpy())
            cv2.imshow('img_1', img_show_1)
            cv2.imshow('img_2', img_show_2)
            cv2.waitKey(0)
            img_1 = transf_training(img_1)
            img_2 = transf_training(img_2)
            print(img_1.shape, img_1.dtype, img_1.device)
            print(img_1[0])

def test_ema_beta_scheduler():
    base_beta = 0.996
    batch_size = 256
    dataset_size = 50000
    total_epochs = 100
    for i in range(0, int(dataset_size*total_epochs/batch_size)):
        current_beta = 1 - (1 - base_beta) * (math.cos(math.pi * i / (dataset_size*total_epochs/batch_size)) + 1) / 2
        print(f'Step {i}: beta = {current_beta}')

### MAIN ###

if __name__ == '__main__':

    batch_size = 128
    warmup_epochs = 10
    total_epochs = 100

    #### TESTS ####
    # test_lr_scheduler()
    # test_augmentations()
    # test_ema_beta_scheduler()
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.float32
    if 'cuda' in device:
        dtype = torch.bfloat16

    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    # Remove classifier
    model = Sequential(
        model.features,
        model.avgpool,
        torch.nn.Flatten(start_dim=1)
    )
    # Put all to device and cast to dtype
    model = model.to(device=device, dtype=dtype)
    # Try to compile the model
    try:
        model.compile()
        print('Model compiled successfully')
    except Exception as e:
        print(f'Model compilation failed, running without compilation: {e}')

    train_dataset = DummyDataset('/mnt/e/EsselungaDataCollection/fake/2/2026/1/21/frames/9719',
                                 interm_transform_1=augmentation_transforms_1,
                                 interm_transform_2=augmentation_transforms_2,
                                 dtype=dtype,
                                 device=device)
    train_dataset_size = len(train_dataset)
    # eval_dataset = DummyDataset('/mnt/e/EsselungaDataCollection/fake/2/2026/1/21/frames/9531',
    #                             interm_transform_1=evaluation_transforms,
    #                             interm_transform_2=evaluation_transforms,
    #                             dtype=dtype,
    #                             device=device)

    # # Lars seems very complex, for now let's use Adam and see if it works
    trainer = BYOLTrainer(
        net = model,
        image_size = 224,
        hidden_layer = -1,
        learning_rate = 0.4, # base learning rate, will be scaled by scheduler
        dataset = train_dataset,
        num_train_steps = total_epochs * train_dataset_size // batch_size,
        optimizer_class = Adam,
        batch_size = batch_size,
        device=device,
        net_dtype=dtype,
        scheduler_class = BYOLLRScheduler,
        checkpoint_every = (train_dataset_size // batch_size), # every epoch
        checkpoint_folder = './checkpoints',
        optimizer_kwargs = {
            'weight_decay': 1.5e-6,
        },
        scheduler_kwargs = {
            'warmup_steps': int(train_dataset_size*warmup_epochs/batch_size),
            'total_steps': int(train_dataset_size*total_epochs/batch_size),
            'batch_size': batch_size
        },
        byol_kwargs = {
            'total_train_steps': total_epochs * train_dataset_size // batch_size,
            'base_moving_average_decay': 0.9995, 
            # Note: 0.996 works well with batch size 4095, but we work with smaller batches
        },
        dataloader_kwargs = {
            'num_workers': 4,
            'persistent_workers': True
        }
    )

    trainer()


