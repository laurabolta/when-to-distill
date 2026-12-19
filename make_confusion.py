import os
import sys
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import torch
from torch.utils.data import DataLoader

import config
import data
import evaluate_attacks

F = config.MAIN_LABEL_FRAC 
FIG_DIR = 'figures' if config.DATASET == 'stl10' else os.path.join('figures', config.DATASET)
os.makedirs(FIG_DIR, exist_ok=True)
EPS = 2 / 255 

#MODELS = [
    ('Scratch',       f'scratch_frac{F}.pt',                    'resnet18'),
    ('Pipeline A',    f'pipelineA_resnet50_frac{F}.pt',         'resnet50_student'),
    ('Control B-unl', f'pipelineBunl_resnet50_T4_frac{F}.pt',   'resnet18'),
]

#same style as make_figures.py
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'Nimbus Roman', 'DejaVu Serif'],
    'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
    'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
    'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
})
FULL_W = 7.0
CMAP = LinearSegmentedColormap.from_list('indigo', ['#ffffff', '#c5cae9', '#5c6bc0', '#1a237e'])
SHORT_NAMES = {'English springer': 'springer', 'cassette player': 'cassette', 'garbage truck': 'garb. truck',
               'French horn': 'Fr. horn', 'chain saw': 'chain saw', 'golf ball': 'golf ball'}


def predictions(model, loader, attack=None):
    ys, preds = [], []
    for x, y in loader:
        x, y = x.to(config.device), y.to(config.device)
        if attack is not None:
            x = attack(model, x, y, EPS)
        with torch.no_grad():
            preds.append(model(x).argmax(dim=1).cpu())
        ys.append(y.cpu())
    return torch.cat(ys).numpy(), torch.cat(preds).numpy()


def confusion(y_true, y_pred, n=config.NUM_CLASSES):
    counts = np.zeros((n, n), dtype=int)
    np.add.at(counts, (y_true, y_pred), 1)
    return counts


def plot(matrices, classes, title, file_name):
    names = [SHORT_NAMES.get(c, c) for c in classes]
    fig, axes = plt.subplots(1, len(matrices), figsize=(FULL_W, FULL_W / len(matrices) + 0.55))
    axes = np.atleast_1d(axes)
    for ax, (model_name, counts) in zip(axes, matrices.items()):
        pct = 100 * counts / counts.sum(axis=1, keepdims=True).clip(min=1)
        acc = np.trace(counts) / counts.sum()
        im = ax.imshow(pct, cmap=CMAP, vmin=0, vmax=100)
        for i in range(len(classes)):
            for j in range(len(classes)):
                v = pct[i, j]
                if v >= 1 or i == j:
                    ax.text(j, i, f'{v:.0f}', ha='center', va='center', fontsize=5.5,
                            color='white' if v > 55 else '#191919')
        ax.set_title(f'{model_name} (accuracy {acc:.1%})')
        ax.set_xticks(range(len(classes)), names, rotation=60, ha='right', rotation_mode='anchor')
        ax.set_yticks(range(len(classes)), names if ax is axes[0] else [])
        ax.set_xlabel('predicted class')
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel('true class')
    fig.suptitle(title, fontsize=9, y=1.0)
    fig.tight_layout(w_pad=0.6)
    cbar = fig.colorbar(im, ax=list(axes), fraction=0.015, pad=0.015)
    cbar.set_label('% of the true class', fontsize=7)
    cbar.ax.tick_params(labelsize=6)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIG_DIR, f'{file_name}.{ext}'))
    plt.close(fig)
    print('saved', os.path.join(FIG_DIR, file_name + '.pdf'))


def top_mistakes(counts, classes, k=5):
    off = counts.copy()
    np.fill_diagonal(off, 0)
    order = np.dstack(np.unravel_index(np.argsort(-off, axis=None), off.shape))[0][:k]
    per_class = counts.sum(axis=1)
    return [f'{classes[i]} -> {classes[j]}: {off[i, j]} images ({100 * off[i, j] / per_class[i]:.0f}% of {classes[i]})'
            for i, j in order if off[i, j] > 0]


def main():
    classes = data.class_names()
    test_loader = DataLoader(data.get_test_set(), batch_size=256, shuffle=False, num_workers=config.NUM_WORKERS)
    attack_loader = evaluate_attacks.get_attack_loader()

    clean, attacked = {}, {}
    for name, file_name, backbone in MODELS:
        if not os.path.exists(os.path.join(config.OUTPUT_DIR, file_name)):
            print(f'(skipping {name}: {file_name} not found)')
            continue
        print(f'{name}: predicting on the test set and on the attacked images...')
        model = evaluate_attacks.load_model(file_name, backbone)
        clean[name] = confusion(*predictions(model, test_loader))
        attacked[name] = confusion(*predictions(model, attack_loader, attack=evaluate_attacks.pgd))

    if not clean:
        print('No models found, nothing to do.')
        return

    dataset_name = {'stl10': 'STL-10', 'imagenette': 'Imagenette'}[config.DATASET]
    plot(clean, classes, f'{dataset_name}: confusion matrices on the clean test set', 'fig_confusion_clean')
    plot(attacked, classes, f'{dataset_name}: confusion matrices under PGD attack ($\\epsilon$ = 2/255, 1,000 test images)',
         'fig_confusion_pgd')

    results = {'classes': classes,
               'clean': {k: v.tolist() for k, v in clean.items()},
               'pgd_2/255': {k: v.tolist() for k, v in attacked.items()}}
    with open(os.path.join(config.OUTPUT_DIR, 'confusion_results.json'), 'w') as f:
        json.dump(results, f, indent=1)

    print('\nMost common mistakes:')
    for setting, mats in [('clean', clean), ('PGD 2/255', attacked)]:
        for name, counts in mats.items():
            print(f'  [{setting}] {name}:')
            for line in top_mistakes(counts, classes):
                print('      ' + line)


if __name__ == '__main__':
    main()
