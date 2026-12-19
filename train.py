import json
import time

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import torch
from torch import nn

import config


def top1_acc(pred, y):
    """calculates accuracy over a batch as a float
    given predicted logits 'pred' and integer targets 'y'"""
    return (pred.argmax(dim=1) == y).float().mean().item()


class TrainingMetrics:
    def __init__(self):
        self.train_loss = []
        self.train_acc = []
        self.val_loss = []
        self.val_acc = []
        self.extra_loss = []

        self.step = 0
        self.epoch_steps = [0]

    def log_train(self, loss: float, acc: float, extra_loss: float = None):
        self.train_loss.append(loss)
        self.train_acc.append(acc)
        if extra_loss is not None:
            self.extra_loss.append(extra_loss)
        self.step += 1

    def log_val(self, loss: float, acc: float):
        self.val_loss.append(loss)
        self.val_acc.append(acc)
        self.epoch_steps.append(self.step)

    @property
    def epoch_train_loss(self):
        return np.mean(self.train_loss[self.epoch_steps[-2]:self.epoch_steps[-1]])

    @property
    def epoch_train_acc(self):
        return np.mean(self.train_acc[self.epoch_steps[-2]:self.epoch_steps[-1]])

    @property
    def best_val_acc(self):
        return float(np.max(self.val_acc))

    def save(self, path):
        with open(path, 'w') as f:
            json.dump(self.__dict__, f)

    def plot(self, title='', save_path=None):
        fig, (loss_ax, acc_ax) = plt.subplots(1, 2, figsize=(10, 4))

        window = min(20, len(self.train_loss))
        smooth = lambda v: np.convolve(v, np.ones(window) / window, mode='valid')
        smooth_steps = np.arange(window, len(self.train_loss) + 1)

        loss_ax.plot(smooth_steps, smooth(self.train_loss), c='tab:orange', linestyle=':', label='train loss')
        loss_ax.plot(self.epoch_steps[1:], self.val_loss, c='tab:orange', label='val loss')
        loss_ax.set_xlabel('Training step'); loss_ax.set_ylabel('Loss'); loss_ax.legend()

        acc_ax.plot(smooth_steps, smooth(self.train_acc), c='tab:blue', linestyle=':', label='train acc')
        acc_ax.plot(self.epoch_steps[1:], self.val_acc, c='tab:blue', label='val acc')
        acc_ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1.0))
        acc_ax.set_xlabel('Training step'); acc_ax.set_ylabel('Accuracy'); acc_ax.legend()

        fig.suptitle(title)
        fig.tight_layout()
        if save_path is not None:
            fig.savefig(save_path, dpi=150)
        plt.show()


def evaluate_model(model: nn.Module,
                   loader: torch.utils.data.DataLoader,
                   loss_func: nn.Module = nn.CrossEntropyLoss()):
    model.eval()
    batch_losses, batch_accs = [], []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(config.device), y.to(config.device)
            pred = model(x)
            batch_losses.append(loss_func(pred, y).item())
            batch_accs.append(top1_acc(pred, y))

    return float(np.mean(batch_losses)), float(np.mean(batch_accs))


def train_supervised(model: nn.Module,
                     train_loader: torch.utils.data.DataLoader,
                     val_loader: torch.utils.data.DataLoader,
                     num_epochs: int,
                     lr: float = config.LR, 
                     l2_reg: float = config.WEIGHT_DECAY,
                     save_path: str = None,
                     title: str = '',   
                     use_amp: bool = True, 
                    ):

    loss_func = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=l2_reg)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_epochs)

    use_amp = use_amp and torch.cuda.is_available()
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    metrics = TrainingMetrics()
    best_val_acc = -1.0

    print(f'Training {title} for {num_epochs} epochs ({len(train_loader)} batches per epoch)')

    for e in range(num_epochs):
        start_time = time.time()
        model.train()

        for x, y in train_loader:
            x, y = x.to(config.device), y.to(config.device)

            opt.zero_grad()

            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
                pred = model(x)
                batch_loss = loss_func(pred, y)

            scaler.scale(batch_loss).backward()
            scaler.step(opt)
            scaler.update()

            metrics.log_train(loss=batch_loss.item(), acc=top1_acc(pred, y))

        scheduler.step()

        val_loss, val_acc = evaluate_model(model, val_loader, loss_func)
        metrics.log_val(loss=val_loss, acc=val_acc)

        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
            if save_path is not None:
                torch.save(model.state_dict(), save_path)

        epoch_time = time.time() - start_time
        print(f'epoch:{e:>3} | loss: {metrics.epoch_train_loss:.2f} | {val_loss:.2f}   '
              f'acc: {metrics.epoch_train_acc:.1%} | {val_acc:.1%}   '
              f'({epoch_time:.0f}s){"  <- best" if is_best else ""}')

    print(f'Best validation accuracy ({title}): {best_val_acc:.1%}')
    return metrics