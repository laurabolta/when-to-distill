import os
import re
import sys
import json

if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

import config
import data
import networks


#attack settings
EPSILONS = [2/255, 4/255, 8/255]
PGD_STEPS = 10
IMAGES_PER_CLASS = 100 #= 1000 imgs


LABEL_FRAC = config.MAIN_LABEL_FRAC
MODELS = [
    ('Scratch (10% labels)',  'scratch_frac0.1.pt',                     'resnet18'),
    ('Scratch',               f'scratch_frac{LABEL_FRAC}.pt',                    'resnet18'),
    ('Pipeline A',            f'pipelineA_resnet50_frac{LABEL_FRAC}.pt',         'resnet50_student'),
    ('Pipeline B (T=1)',      f'pipelineB_resnet50_T1_frac{LABEL_FRAC}.pt',      'resnet18'),
    ('Pipeline B (T=4)',      f'pipelineB_resnet50_T4_frac{LABEL_FRAC}.pt',      'resnet18'),
    ('Pipeline B (T=20)',     f'pipelineB_resnet50_T20_frac{LABEL_FRAC}.pt',     'resnet18'),
    ('Control C',             f'pipelineC_resnet50_frac{LABEL_FRAC}.pt',         'resnet50_student'),
    ('Control B-unl',         f'pipelineBunl_resnet50_T4_frac{LABEL_FRAC}.pt',   'resnet18'),
    ('Teacher (ResNet-50)',   f'teacher_resnet50_frac{LABEL_FRAC}.pt',           'resnet50'),
]
if config.DATASET != 'stl10':
    MODELS = [m for m in MODELS if m[0] != 'Scratch (10% labels)']


def get_attack_loader():
    test_set = data.get_test_set()
    labels = data.get_labels(test_set)
    rng = np.random.default_rng(config.SEED)
    idx = []
    for c in range(config.NUM_CLASSES):
        class_idx = np.where(labels == c)[0]
        idx += rng.choice(class_idx, IMAGES_PER_CLASS, replace=False).tolist()
    return DataLoader(Subset(test_set, idx), batch_size=100, shuffle=False,
                      num_workers=config.NUM_WORKERS)


def load_model(file_name, backbone):
    if backbone == 'resnet50_student':
        backbone = 'resnet18'
    model = networks.build_model(backbone, num_classes=config.NUM_CLASSES)
    path = os.path.join(config.OUTPUT_DIR, file_name)
    model.load_state_dict(torch.load(path, map_location=config.device))
    model.eval() #attacks are always done in eval mode (error)
    return model


def fgsm(model, x, y, eps, logit_scale=1.0):
    delta = torch.zeros_like(x, requires_grad=True)
    loss = F.cross_entropy(model(x + delta) / logit_scale, y)
    grad = torch.autograd.grad(loss, delta)[0] 
    delta = eps * grad.sign()
    return (x + delta).clamp(0, 1).detach()


def pgd(model, x, y, eps, steps=PGD_STEPS, logit_scale=1.0):
    alpha = eps / 4
    delta = torch.zeros_like(x) 
    for _ in range(steps):
        delta.requires_grad_(True)
        loss = F.cross_entropy(model(x + delta) / logit_scale, y)
        grad = torch.autograd.grad(loss, delta)[0]
        delta = delta.detach() + alpha * grad.sign() 
        delta = delta.clamp(-eps, eps) 
        delta = (x + delta).clamp(0, 1) - x  
    return (x + delta).detach()


def accuracy(model, loader, attack=None, eps=None, logit_scale=1.0):
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(config.device), y.to(config.device)
        if attack is not None:
            x = attack(model, x, y, eps, logit_scale=logit_scale) #needs gradients so outside no_grad
        with torch.no_grad():
            correct += (model(x).argmax(dim=1) == y).sum().item()
        total += len(y)
    return correct / total


def plot_results(results, save_path):
    eps_labels = [f'{round(e * 255)}/255' for e in EPSILONS]
    x_pos = [0] + list(range(1, len(EPSILONS) + 1)) #0 = clean images
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, attack_name in zip(axes, ['FGSM', 'PGD']):
        for name, r in results.items():
            accs = [r['clean']] + [r[f'{attack_name} {lab}'] for lab in eps_labels]
            ax.plot(x_pos, accs, marker='o', label=name)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(['clean'] + eps_labels)
        ax.set_xlabel('epsilon (max change per pixel)')
        ax.set_title(attack_name)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    axes[0].set_ylabel('Accuracy on 1,000 test images')
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.show()


def main():
    print(f'Device: {config.device} | dataset: {config.DATASET}')
    if config.device.type == 'cpu':
        print('WARNING: no GPU, the attacks will be slow.')

    loader = get_attack_loader()
    eps_labels = [f'{round(e * 255)}/255' for e in EPSILONS]

    results = {}
    for name, file_name, backbone in MODELS:
        if not os.path.exists(os.path.join(config.OUTPUT_DIR, file_name)):
            print(f'(skipping {name}: {file_name} not found)')
            continue

        print(f'--- {name} ---')
        model = load_model(file_name, backbone)
        r = {'clean': accuracy(model, loader)}
        for eps, lab in zip(EPSILONS, eps_labels):
            r[f'FGSM {lab}'] = accuracy(model, loader, fgsm, eps)
            r[f'PGD {lab}'] = accuracy(model, loader, pgd, eps)

        #gradient masking check, only for distilled students with T > 1
        match = re.search(r'_T(\d+)_', file_name)
        if match and int(match.group(1)) > 1:
            T = int(match.group(1))
            for eps, lab in zip(EPSILONS, eps_labels):
                r[f'PGD logits/T {lab}'] = accuracy(model, loader, pgd, eps, logit_scale=T)

        results[name] = r
        print('  ' + ' | '.join(f'{k}: {v:.1%}' for k, v in r.items()))

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    with open(os.path.join(config.OUTPUT_DIR, 'attack_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    columns = ['clean'] + [f'{a} {lab}' for a in ['FGSM', 'PGD'] for lab in eps_labels]
    print('\n' + f'{"model":<22}' + ''.join(f'{c:>12}' for c in columns))
    for name, r in results.items():
        print(f'{name:<22}' + ''.join(f'{r[c]:>12.1%}' for c in columns))

    plot_results(results, os.path.join(config.OUTPUT_DIR, 'attack_curves.png'))
    return results


if __name__ == '__main__':
    main()
