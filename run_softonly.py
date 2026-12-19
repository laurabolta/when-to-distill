import os
import json

import torch
import torch.nn.functional as F

import config
import data
import networks
import train
import run_pipeline_b
import evaluate_attacks

T = 20
LABEL_FRAC = config.MAIN_LABEL_FRAC
RUN_NAME = f'pipelineBsoftonly_resnet50_T{T}_frac{LABEL_FRAC}'
NORMAL_B = f'pipelineB_resnet50_T{T}_frac{LABEL_FRAC}.pt'


def train_soft_only():
    model_path = os.path.join(config.OUTPUT_DIR, f'{RUN_NAME}.pt')
    if os.path.exists(model_path):
        print(f'{RUN_NAME}.pt already exists, not training it again.')
        return
    torch.manual_seed(config.TRAIN_SEED)
    train_loader, val_loader, test_loader = data.get_labelled_loaders(label_frac=LABEL_FRAC)
    teacher = run_pipeline_b.get_finetuned_teacher('resnet50', LABEL_FRAC, train_loader, val_loader, test_loader,
                                                 num_epochs=config.EPOCHS)
    torch.manual_seed(config.TRAIN_SEED)
    student = networks.build_model('resnet18', num_classes=config.NUM_CLASSES)
    metrics = run_pipeline_b.distil_model(student, teacher, train_loader, val_loader,
                                          num_epochs=config.EPOCHS, temperature=T, alpha=1.0,
                                          save_path=model_path, title=RUN_NAME)
    student.load_state_dict(torch.load(model_path, map_location=config.device))
    _, test_acc = train.evaluate_model(student, test_loader)
    print(f'TEST accuracy ({RUN_NAME}): {test_acc:.1%}')
    metrics.save(os.path.join(config.OUTPUT_DIR, f'{RUN_NAME}_metrics.json'))


def logit_stats(model, loader):
    max_logits, max_probs, grad_norms, zero_grads, n = [], [], [], 0, 0
    for x, y in loader:
        x, y = x.to(config.device), y.to(config.device)
        x = x.clone().requires_grad_(True)
        logits = model(x)
        loss = F.cross_entropy(logits, y, reduction='sum')
        grad = torch.autograd.grad(loss, x)[0]
        g = grad.flatten(1).abs().sum(1)
        zero_grads += (g == 0).sum().item()
        n += len(y)
        grad_norms.append(g.detach().cpu())
        max_logits.append(logits.max(1).values.detach().cpu())
        max_probs.append(F.softmax(logits, 1).max(1).values.detach().cpu())
    return {'mean_max_logit': torch.cat(max_logits).mean().item(),
            'mean_max_softmax': torch.cat(max_probs).mean().item(),
            'median_gradient_size': torch.cat(grad_norms).median().item(),
            'images_with_zero_gradient': zero_grads / n}


def attacks(model, loader):
    r = {'clean': evaluate_attacks.accuracy(model, loader)}
    for eps in evaluate_attacks.EPSILONS:
        lab = f'{round(eps * 255)}/255'
        r[f'FGSM {lab}'] = evaluate_attacks.accuracy(model, loader, evaluate_attacks.fgsm, eps)
        r[f'PGD {lab}'] = evaluate_attacks.accuracy(model, loader, evaluate_attacks.pgd, eps)
        r[f'PGD logits/T {lab}'] = evaluate_attacks.accuracy(model, loader, evaluate_attacks.pgd, eps, logit_scale=T)
    return r


def main():
    print(f'Device: {config.device} | dataset: {config.DATASET}')
    train_soft_only()

    loader = evaluate_attacks.get_attack_loader()
    _, _, test_loader = data.get_labelled_loaders(label_frac=LABEL_FRAC)
    results = {}
    for name, file_name in [(f'B, T={T}, alpha=0.9 (normal)', NORMAL_B),
                            (f'B, T={T}, alpha=1.0 (soft only)', f'{RUN_NAME}.pt')]:
        if not os.path.exists(os.path.join(config.OUTPUT_DIR, file_name)):
            print(f'(skipping {name}: {file_name} not found)')
            continue
        print(f'\nEvaluating {name}...')
        model = evaluate_attacks.load_model(file_name, 'resnet18')
        _, test_acc = train.evaluate_model(model, test_loader)
        results[name] = {'test_acc': test_acc, **logit_stats(model, loader), **attacks(model, loader)}

    with open(os.path.join(config.OUTPUT_DIR, 'softonly_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    names = list(results)
    rows = ['test_acc', 'mean_max_logit', 'mean_max_softmax', 'median_gradient_size', 'images_with_zero_gradient', 'clean']
    for eps in evaluate_attacks.EPSILONS:
        lab = f'{round(eps * 255)}/255'
        rows += [f'FGSM {lab}', f'PGD {lab}', f'PGD logits/T {lab}']
    print('\n' + ' ' * 28 + ''.join(f'{n:>34}' for n in names))
    for row in rows:
        vals = []
        for n in names:
            v = results[n][row]
            pct = row not in ('mean_max_logit', 'median_gradient_size')
            vals.append(f'{v:>34.1%}' if pct else f'{v:>34.4g}')
        print(f'{row:28s}' + ''.join(vals))
    print('\nHow to read it: if the soft-only student is much more robust with normal PGD than with PGD on')
    print('logits / T (or has many images with zero gradient), it has gradient masking and the hard loss')
    print('is what protects our normal students. Saved: outputs/softonly_results.json')


if __name__ == '__main__':
    main()
