import os
import sys
import json

if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset

import config
import data
import networks
import train


#ettings for the pretext task
NUM_TRAIN_IMAGES = 30000 
NUM_VAL_IMAGES = 5000
PRETEXT_EPOCHS = 30
NUM_ROTATIONS = 4


class RotationDataset(Dataset):
    def __init__(self, image_dataset, random=True):
        self.image_dataset = image_dataset
        self.random = random

    def __len__(self):
        return len(self.image_dataset)

    def __getitem__(self, i):
        img, _ = self.image_dataset[i]

        if self.random:
            k = torch.randint(NUM_ROTATIONS, (1,)).item()
        else:
            k = i % NUM_ROTATIONS 

        rotated = torch.rot90(img, k, dims=[1, 2])
        return rotated, k


def get_rotation_loaders(num_train=NUM_TRAIN_IMAGES, num_val=NUM_VAL_IMAGES):
    unlabeled_aug, unlabeled_plain = data.get_unlabeled_pool()

    train_idx, val_idx = data.split_unlabeled(len(unlabeled_aug), num_train, num_val)

    train_set = RotationDataset(Subset(unlabeled_aug, train_idx), random=True)
    val_set = RotationDataset(Subset(unlabeled_plain, val_idx), random=False)

    train_loader = DataLoader(train_set, batch_size=config.BATCH_SIZE, shuffle=True,
                              num_workers=config.NUM_WORKERS, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=config.BATCH_SIZE, shuffle=False,
                            num_workers=config.NUM_WORKERS, pin_memory=True)
    return train_loader, val_loader


def main(backbone_name='resnet50', num_train=NUM_TRAIN_IMAGES, num_epochs=PRETEXT_EPOCHS):

    run_name = f'pretext_{backbone_name}'
    print(f'===== {run_name} ({config.DATASET}) =====')

    if not torch.cuda.is_available() and torch.backends.mps.is_available():
        config.device = torch.device('mps')
    print(f'Device: {config.device}')
    if config.device.type == 'cpu':
        print('WARNING: no GPU found. This will be VERY slow (probably days). Stop it and use a GPU.')

    torch.manual_seed(config.TRAIN_SEED)

    train_loader, val_loader = get_rotation_loaders(num_train=num_train)
    print(f'{len(train_loader.dataset)} train images, {len(val_loader.dataset)} val images (unlabeled)')

    model = networks.build_model(backbone_name, num_classes=NUM_ROTATIONS)
    model = model.to(config.device)
    print(f'{backbone_name}: {networks.count_parameters(model):,} parameters')

    model_path = os.path.join(config.OUTPUT_DIR, f'{run_name}.pt')
    metrics = train.train_supervised(model, train_loader, val_loader,
                                     num_epochs=num_epochs,
                                     save_path=model_path,
                                     title=run_name)

    metrics.save(os.path.join(config.OUTPUT_DIR, f'{run_name}_metrics.json'))
    metrics.plot(title=f'{run_name} (rotation prediction)',
                 save_path=os.path.join(config.OUTPUT_DIR, f'{run_name}_curves.png'))

    results = {'run': run_name,
               'backbone': backbone_name,
               'num_train_images': len(train_loader.dataset),
               'num_val_images': len(val_loader.dataset),
               'num_epochs': num_epochs,
               'best_val_rotation_acc': metrics.best_val_acc,
               'num_parameters': networks.count_parameters(model)}
    with open(os.path.join(config.OUTPUT_DIR, f'{run_name}_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print(f'Saved the pretext teacher in {model_path}')
    return model, metrics


if __name__ == '__main__':
    backbone_name = sys.argv[1] if len(sys.argv) > 1 else 'resnet50'
    num_train = int(sys.argv[2]) if len(sys.argv) > 2 else NUM_TRAIN_IMAGES
    num_epochs = int(sys.argv[3]) if len(sys.argv) > 3 else PRETEXT_EPOCHS
    main(backbone_name=backbone_name, num_train=num_train, num_epochs=num_epochs)
