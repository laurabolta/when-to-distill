#Everything related to the datasets: downloading them, splitting them and building the DataLoaders.

import os

import numpy as np
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.datasets.utils import download_and_extract_archive

import config


#img transforms
if config.DATASET == 'stl10':
    train_transform = transforms.Compose([
        transforms.RandomCrop(config.IMAGE_SIZE, padding=12), 
        transforms.RandomHorizontalFlip(),      
        transforms.ToTensor(),
    ])
    test_transform = transforms.ToTensor()
else:
    #Imagenette images are not square
    train_transform = transforms.Compose([
        transforms.Resize(config.IMAGE_SIZE),
        transforms.RandomCrop(config.IMAGE_SIZE, padding=20),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    test_transform = transforms.Compose([
        transforms.Resize(config.IMAGE_SIZE),
        transforms.CenterCrop(config.IMAGE_SIZE),
        transforms.ToTensor(),
    ])


IMAGENETTE_URL = 'https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz'
IMAGENETTE_DIR = os.path.join(config.DATA_DIR, 'imagenette2-160')
#for figures
IMAGENETTE_NAMES = {'n01440764': 'tench', 'n02102040': 'English springer', 'n02979186': 'cassette player',
                    'n03000684': 'chain saw', 'n03028079': 'church', 'n03394916': 'French horn',
                    'n03417042': 'garbage truck', 'n03425413': 'gas pump', 'n03445777': 'golf ball',
                    'n03888257': 'parachute'}


def download_imagenette():
    if not os.path.exists(os.path.join(IMAGENETTE_DIR, 'train')):
        download_and_extract_archive(IMAGENETTE_URL, download_root=config.DATA_DIR)


def get_labels(dataset):
    #tthe labels of a dataset as a numpy array
    if hasattr(dataset, 'labels'):
        return np.asarray(dataset.labels)
    return np.asarray(dataset.targets)


def load_train_sets():
    if config.DATASET == 'stl10':
        train_aug = datasets.STL10(root=config.DATA_DIR, split='train', download=True, transform=train_transform)
        train_plain = datasets.STL10(root=config.DATA_DIR, split='train', download=True, transform=test_transform)
    else:
        download_imagenette()
        train_aug = datasets.ImageFolder(os.path.join(IMAGENETTE_DIR, 'train'), transform=train_transform)
        train_plain = datasets.ImageFolder(os.path.join(IMAGENETTE_DIR, 'train'), transform=test_transform)
    return train_aug, train_plain


def get_test_set():
    if config.DATASET == 'stl10':
        return datasets.STL10(root=config.DATA_DIR, split='test', download=True, transform=test_transform)
    download_imagenette()
    return datasets.ImageFolder(os.path.join(IMAGENETTE_DIR, 'val'), transform=test_transform)


def class_names():
    #bc readable class names
    if config.DATASET == 'stl10':
        return ['airplane', 'bird', 'car', 'cat', 'deer', 'dog', 'horse', 'monkey', 'ship', 'truck']
    test_set = get_test_set()
    return [IMAGENETTE_NAMES.get(c, c) for c in test_set.classes]


def split_indices(labels, val_frac, label_frac, seed):
    #val part is always the same, then we keep only label_frac
    #all class has the same number of imgs
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []

    for c in range(config.NUM_CLASSES):
        #random order
        class_idx = np.where(labels == c)[0]
        rng.shuffle(class_idx)

        n_val = int(len(class_idx) * val_frac)
        val_idx += class_idx[:n_val].tolist()

        rest = class_idx[n_val:]
        n_keep = int(len(rest) * label_frac)
        train_idx += rest[:n_keep].tolist()

    return train_idx, val_idx


def get_labelled_loaders(label_frac=1.0):
    train_aug, train_plain = load_train_sets()
    test_set = get_test_set()

    #imgs that go to train and val
    train_idx, val_idx = split_indices(get_labels(train_aug), config.VAL_FRAC, label_frac, config.SEED)
    train_set = Subset(train_aug, train_idx)
    val_set = Subset(train_plain, val_idx)

    train_loader = DataLoader(train_set, batch_size=config.BATCH_SIZE, shuffle=True,
                              num_workers=config.NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=config.BATCH_SIZE, shuffle=False,
                            num_workers=config.NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=config.BATCH_SIZE, shuffle=False,
                             num_workers=config.NUM_WORKERS, pin_memory=True)

    return train_loader, val_loader, test_loader


def get_unlabeled_pool():
    #pool of unlab twice (aug and no aug)
    if config.DATASET == 'stl10':
        pool_aug = datasets.STL10(root=config.DATA_DIR, split='unlabeled', download=True, transform=train_transform)
        pool_plain = datasets.STL10(root=config.DATA_DIR, split='unlabeled', download=True, transform=test_transform)
        return pool_aug, pool_plain

    train_aug, train_plain = load_train_sets()
    _, val_idx = split_indices(get_labels(train_aug), config.VAL_FRAC, 1.0, config.SEED)
    pool_idx = sorted(set(range(len(train_aug))) - set(val_idx))
    return Subset(train_aug, pool_idx), Subset(train_plain, pool_idx)


def split_unlabeled(pool_size, num_train, num_val, seed=config.SEED):
    if pool_size < num_train + num_val:
        num_val = pool_size // 10
        num_train = pool_size - num_val
    order = np.random.default_rng(seed).permutation(pool_size)
    return order[num_val:num_val + num_train].tolist(), order[:num_val].tolist()


def get_unlabeled_loader(transform=train_transform):
    #old helper NO DELETE just incase
    unlabeled_set = datasets.STL10(root=config.DATA_DIR, split='unlabeled', download=True, transform=transform)
    return DataLoader(unlabeled_set, batch_size=config.BATCH_SIZE, shuffle=True,
                      num_workers=config.NUM_WORKERS, pin_memory=True, drop_last=True)
