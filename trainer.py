import torch
from torch.utils.data import DataLoader
from accelerate import Accelerator
from multiprocessing import cpu_count
from tqdm import tqdm
import wandb

class Trainer():
    def __init__(
            self, model, train_dataset, val_dataset,
            path_to_checkpoints,
            batch_size=32,
            num_epochs=10, save_every=1, save_best=False, abort_after=25,
            wandb_logging=False, wandb_key=None, wandb_project=None,
    ):
        assert (num_epochs % save_every == 0)

        self.accelerator = Accelerator(
            split_batches=True,
        )

        train_dataloader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=min(4 * self.num_gpus, cpu_count())
        )
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            num_workers=min(4 * self.num_gpus, cpu_count())
        )
        optim = torch.optim.Adam(model.parameters())
        self.model, self.optim, self.dataloader, self.val_dataloader = self.accelerator.prepare(model, optim, train_dataloader, val_dataloader)

        self.num_epochs = num_epochs
        self.save_every = save_every
        self.save_best = save_best
        self.abort_after = abort_after
        self.path = path_to_checkpoints
        self.wandb_logging = wandb_logging
        self.wandb_key = wandb_key
        self.wandb_project = wandb_project

        self.epoch = 0

    @property
    def device(self):
        return self.accelerator.device
    
    @property
    def num_gpus(self):
        if torch.cuda.is_available():
            return torch.cuda.device_count()
        elif torch.backends.mps.is_available():
            return 1
        else:
            return 0
    

    def save(self, step=None):
        data = {
            'epoch': self.epoch,
            'model': self.accelerator.get_state_dict(self.model),
            'optim': self.optim.state_dict(),
            'scaler': self.accelerator.scaler.state_dict() if self.accelerator.scaler is not None else None
        }
        path = f"{self.path}.pt" if step is None else f"{self.path}_{step}.pt"
        torch.save(data, path)


    def load(self, step=None):
        path = f"{self.path}.pt" if step is None else f"{self.path}_{step}.pt"
        data = torch.load(path, map_location=self.device)

        self.epoch = data['epoch']

        model = self.accelerator.unwrap_model(self.model)
        model.load_state_dict(data['model'])
        self.optim.load_state_dict(data['optim'])

        if self.accelerator.scaler is not None and data['scaler'] is not None:
            self.accelerator.scaler.load_state_dict(data['scaler'])


    def train(self):
        if self.wandb_logging:
            assert (self.wandb_key is not None)
            wandb.login(key=self.wandb_key)
            wandb.init(project=self.wandb_project)
        
        if self.save_best:
            # save model every time validation loss improves, stop training after some number of steps without improvement
            best_loss = torch.inf
            steps_without_improvement = 0
            with tqdm(
                total = float('inf'),
                disable = not self.accelerator.is_main_process
            ) as pbar:
                while steps_without_improvement < self.abort_after:

                    for inputs, targets in self.dataloader:
                        self.optim.zero_grad()
                        loss = self.model(inputs, targets)
                        self.accelerator.backward(loss)
                        self.optim.step()

                        if self.accelerator.is_main_process:
                            val_loss = self.evaluate()
                            if self.wandb_logging: wandb.log({"validation loss": val_loss}, step=self.epoch)
                            pbar.set_description(f'Val Loss: {val_loss:.8f}')
                            if val_loss < best_loss:
                                best_loss = val_loss
                                steps_without_improvement = 0
                                self.save('best')
                            else:
                                steps_without_improvement += 1
                    self.epoch += 1
        else:
            # train model for fixed number of epochs, save every fixed number of epochs passed
            with tqdm(
                initial = self.epoch, total = self.num_epochs,
                disable = not self.accelerator.is_main_process
            ) as pbar:
                while self.epoch < self.num_epochs:

                    for inputs, targets in self.dataloader:
                        self.optim.zero_grad()
                        loss = self.model(inputs, targets)
                        self.accelerator.backward(loss)
                        self.optim.step()

                        if self.accelerator.is_main_process:
                            if self.wandb_logging: wandb.log({"loss": loss}, step=self.epoch)
                            pbar.set_description(f'Loss: {loss:.8f}')
                            if (self.epoch+1) % self.save_every == 0:
                                self.save(self.epoch+1)

                    self.epoch += 1
                    pbar.update(1)

        if self.wandb_logging: wandb.finish()


    def evaluate(self):
        self.model.eval()
        losses = 0
        with torch.no_grad():
            for inputs, targets in self.val_dataloader:
                loss = self.model(inputs, targets)
                losses += loss.item()
        self.model.train()
        # technically not accurate since last batch might be smaller, but difference is likely negligible with large datasets
        return losses / len(self.val_dataloader)