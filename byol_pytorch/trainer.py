from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn import Module
from torch.nn import SyncBatchNorm

from torch.optim import Optimizer
from torch.utils.data import Dataset, DataLoader

from byol_pytorch.byol_pytorch import BYOL


# constants


# functions

def exists(v):
    return v is not None

def cycle(dl):
    while True:
        for batch in dl:
            yield batch

# class

class MockDataset(Dataset):
    def __init__(self, image_size, length):
        self.length = length
        self.image_size = image_size

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        return torch.randn(3, self.image_size, self.image_size)

# main trainer

class BYOLTrainer(Module):
    # @beartype
    def __init__(
        self,
        net: Module,
        *,
        image_size: int,
        hidden_layer: str | int,
        learning_rate: float,
        dataset: Dataset,
        num_train_steps: int,
        optimizer_class: Optimizer,
        batch_size: int = 16,
        scheduler_class = None,
        checkpoint_every: int = 1000,
        checkpoint_folder: str = './checkpoints',
        device = 'cpu',
        net_dtype = torch.float32,
        byol_kwargs: dict = dict(),
        optimizer_kwargs: dict = dict(),
        scheduler_kwargs: dict = dict(),
        dataloader_kwargs: dict = dict(),
        eval_dataset: Dataset | None = None,
        eval_transform = None
    ):
        super().__init__()

        if dist.is_initialized() and dist.get_world_size() > 1:
            net = SyncBatchNorm.convert_sync_batchnorm(net)

        self.net = net
        self.device = device
        self.net_dtype = net_dtype

        self.byol = BYOL(net, image_size = image_size, hidden_layer = hidden_layer, dtype = net_dtype, **byol_kwargs)

        self.optimizer = optimizer_class(self.byol.parameters(), lr = learning_rate, **optimizer_kwargs)
        if scheduler_class is not None:
            self.scheduler = scheduler_class(self.optimizer, **scheduler_kwargs)
        else:
            self.scheduler = None

        self.dataloader = DataLoader(dataset, shuffle = True, 
                                     batch_size = batch_size, **dataloader_kwargs)
        if eval_dataset is not None:
            self.eval_dataloader = DataLoader(eval_dataset, shuffle = False, 
                                              batch_size = batch_size, **dataloader_kwargs)
        else:
            self.eval_dataloader = None
        
        self.eval_transform = eval_transform

        self.num_train_steps = num_train_steps

        self.checkpoint_every = checkpoint_every
        self.checkpoint_folder = Path(checkpoint_folder)
        self.checkpoint_folder.mkdir(exist_ok = True, parents = True)
        assert self.checkpoint_folder.is_dir()

        self.register_buffer('step', torch.tensor(0))

    def evaluate(self):
        """Evaluate the model on the evaluation dataset."""
        if not exists(self.eval_dataloader):
            print('No evaluation dataloader available, skipping evaluation')
            return
        
        self.byol.eval()
        eval_loss = 0.0
        num_batches = 0
        
        print('Running evaluation...')
        with torch.no_grad():
            for images in self.eval_dataloader:
                # Apply eval transform if provided
                if exists(self.eval_transform):
                    images = self.eval_transform(images)
                
                images = images.to(device=self.device)
                loss = self.byol(images)
                eval_loss += loss.item()
                num_batches += 1
        
        self.byol.train()
        avg_eval_loss = eval_loss / num_batches if num_batches > 0 else 0.0
        print(f'Evaluation loss: {avg_eval_loss:.3f}')
        return avg_eval_loss

    def forward(self):
        step = self.step.item()
        data_it = cycle(self.dataloader)

        print(f'starting training for {self.num_train_steps} steps on device {self.device} with net dtype {self.net_dtype}')
        print(f'checkpointing every {self.checkpoint_every} steps to folder {self.checkpoint_folder}')

        for _ in range(self.num_train_steps):
            # Get images
            images = next(data_it)
            images = images.to(device = self.device)
            # Forward to model and receive loss
            self.optimizer.zero_grad()
            loss = self.byol(images)
            # Gradient step
            loss.backward()
            # Adjust learning weights
            self.optimizer.step()
            print(f'train step: {step}/{self.num_train_steps} - lr '
                  f'{self.scheduler.get_last_lr() if self.scheduler is not None else self.optimizer.param_groups[0]['lr']}'
                  f' - loss {loss.item():.3f}')
            # Update moving average of target encoder
            with torch.no_grad():
                self.byol.update_moving_average(step)

            if not (step % self.checkpoint_every): # and self.accelerator.is_main_process:
                checkpoint_num = step // self.checkpoint_every
                checkpoint_path = self.checkpoint_folder / f'checkpoint.{checkpoint_num}.pt'
                print(f'saving checkpoint to {checkpoint_path}')
                torch.save(self.net.state_dict(), str(checkpoint_path))
                
                # Evaluate on eval dataset if available
                if exists(self.eval_dataloader):
                    self.evaluate()
            
            step += 1

            if self.scheduler is not None:
                self.scheduler.step()

        print('training complete')
