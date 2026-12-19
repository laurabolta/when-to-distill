import os
import json
import math

import numpy as np
import torch
from torch.utils.data import DataLoader

import config
import data
import networks
import evaluate_attacks

if config.TRAIN_SEED != 0:
    raise SystemExit('Run make_stats.py WITHOUT TRAIN_SEED: it finds the seed folders by itself.')

F = config.MAIN_LABEL_FRAC
BASE_DIR = config.OUTPUT_DIR
FIG_DIR = 'figures' if config.DATASET == 'stl10' else os.path.join('figures', config.DATASET)
os.makedirs(FIG_DIR, exist_ok=True)
EPS = 2 / 255

MODELS = [
    ('Scratch',          f'scratch_frac{F}.pt',                    'resnet18'),
    ('Pipeline A',       f'pipelineA_resnet50_frac{F}.pt',         'resnet18'),
    ('Pipeline B (T=4)', f'pipelineB_resnet50_T4_frac{F}.pt',      'resnet18'),
    ('Control C',        f'pipelineC_resnet50_frac{F}.pt',         'resnet18'),
    ('Control B-unl',    f'pipelineBunl_resnet50_T4_frac{F}.pt',   'resnet18'),
    ('Teacher',          f'teacher_resnet50_frac{F}.pt',           'resnet50'),
]


COMPARISONS = [
    ('B-unl vs B',        'Control B-unl', 'Pipeline B (T=4)', 'adding the unlabelled images'),
    ('A vs B',            'Pipeline A',    'Pipeline B (T=4)', 'our original question (order)'),
    ('A vs C',            'Pipeline A',    'Control C',        'fine-tuning the teacher first'),
    ('C vs B-unl',        'Control C',     'Control B-unl',    'features vs logits'),
    ('A vs Scratch',      'Pipeline A',    'Scratch',          'pipeline A vs no teacher'),
    ('B-unl vs Scratch',  'Control B-unl', 'Scratch',          'best student vs no teacher'),
    ('Teacher vs Scratch','Teacher',       'Scratch',          'big teacher vs small model'),
]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return centre - half, centre + half


def mcnemar(correct1, correct2):
    b = int(np.sum(correct1 & ~correct2))
    c = int(np.sum(~correct1 & correct2))
    n = b + c
    if n == 0:
        return b, c, 1.0
    if n <= 50:
        k = min(b, c)
        p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    else:
        chi2 = (abs(b - c) - 1) ** 2 / n
        p = math.erfc(math.sqrt(chi2 / 2))
    return b, c, min(p, 1.0)


def stars(p):
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'n.s.'


def load(path, backbone):
    model = networks.build_model(backbone, num_classes=config.NUM_CLASSES)
    model.load_state_dict(torch.load(path, map_location=config.device))
    return model.to(config.device).eval()


def correct_per_image(model, loader, attack=False):
    out = []
    for x, y in loader:
        x, y = x.to(config.device), y.to(config.device)
        if attack:
            x = evaluate_attacks.pgd(model, x, y, EPS)
        with torch.no_grad():
            out.append((model(x).argmax(1) == y).cpu())
    return torch.cat(out).numpy()


def seed_dirs():
    dirs = {0: BASE_DIR}
    for s in range(1, 10):
        d = os.path.join(BASE_DIR, f'seed{s}')
        if os.path.isdir(d):
            dirs[s] = d
    return dirs


def predictions_for_seed(seed, folder, test_loader, attack_loader):
    cache = os.path.join(folder, 'per_image_correct.npz')
    saved = dict(np.load(cache)) if os.path.exists(cache) else {}
    for name, file_name, backbone in MODELS:
        path = os.path.join(folder, file_name)
        if f'{name}|clean' in saved or not os.path.exists(path):
            continue
        print(f'  seed {seed}: {name}...')
        model = load(path, backbone)
        saved[f'{name}|clean'] = correct_per_image(model, test_loader)
        saved[f'{name}|pgd'] = correct_per_image(model, attack_loader, attack=True)
    if saved:
        np.savez(cache, **saved)
    return {k: v.astype(bool) for k, v in saved.items()}


def main():
    test_loader = DataLoader(data.get_test_set(), batch_size=256, shuffle=False, num_workers=config.NUM_WORKERS)
    attack_loader = evaluate_attacks.get_attack_loader()

    preds = {}
    for seed, folder in seed_dirs().items():
        p = predictions_for_seed(seed, folder, test_loader, attack_loader)
        if p:
            preds[seed] = p
    seeds = sorted(preds)
    print(f'\nSeeds found: {seeds}')
    names = [m[0] for m in MODELS if f'{m[0]}|clean' in preds[0]]

    rows = {}
    for name in names:
        r = {}
        for setting in ('clean', 'pgd'):
            c0 = preds[0][f'{name}|{setting}']
            lo, hi = wilson(c0.sum(), len(c0))
            per_seed = [preds[s][f'{name}|{setting}'].mean() for s in seeds if f'{name}|{setting}' in preds[s]]
            r[setting] = {'seed0': float(c0.mean()), 'ci95': [lo, hi], 'n_images': len(c0),
                          'per_seed': [float(v) for v in per_seed],
                          'mean': float(np.mean(per_seed)),
                          'std': float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else None}
        rows[name] = r

    print('\n=== Accuracy: seed 0 with 95% CI | mean +- std over seeds ===')
    for name in names:
        line = f'{name:18s}'
        for setting, label in (('clean', 'clean'), ('pgd', 'PGD 2/255')):
            r = rows[name][setting]
            line += f" | {label}: {100*r['seed0']:5.1f} [{100*r['ci95'][0]:.1f}, {100*r['ci95'][1]:.1f}]"
            if r['std'] is not None:
                line += f" mean {100*r['mean']:.1f} +- {100*r['std']:.1f} (n={len(r['per_seed'])})"
        print(line)

    comps = []
    print('\n=== McNemar tests (paired, same images). diff = model 1 - model 2, in points ===')
    for cname, m1, m2, what in COMPARISONS:
        if m1 not in names or m2 not in names:
            continue
        entry = {'name': cname, 'model1': m1, 'model2': m2, 'tests': what}
        for setting in ('clean', 'pgd'):
            per_seed = []
            for s in seeds:
                k1, k2 = f'{m1}|{setting}', f'{m2}|{setting}'
                if k1 in preds[s] and k2 in preds[s]:
                    a, b_ = preds[s][k1], preds[s][k2]
                    b, c, p = mcnemar(a, b_)
                    per_seed.append({'seed': s, 'diff': float(100 * (a.mean() - b_.mean())), 'b': b, 'c': c, 'p': p})
            entry[setting] = per_seed
            s0 = per_seed[0]
            same_sign = sum(np.sign(x['diff']) == np.sign(s0['diff']) for x in per_seed)
            signif = sum(x['p'] < 0.05 for x in per_seed)
            print(f"{cname:18s} {setting:5s}: seed 0 diff {s0['diff']:+5.1f} (b={s0['b']}, c={s0['c']}) "
                  f"p={s0['p']:.2g} {stars(s0['p']):4s} | same direction in {same_sign}/{len(per_seed)} seeds, "
                  f"significant in {signif}/{len(per_seed)}")
        comps.append(entry)

    with open(os.path.join(BASE_DIR, 'stats_results.json'), 'w') as f:
        json.dump({'seeds': seeds, 'accuracy': rows, 'mcnemar': comps}, f, indent=1)

    multi = len(seeds) > 1
    lines = [r'\begin{tabular}{l' + ('rr' if multi else '') + 'rr}', r'\toprule',
             'Model & Test acc. [95\\% CI] & PGD $2/255$ [95\\% CI]' +
             (f' & Test acc. (mean $\\pm$ std, {len(seeds)} seeds) & PGD (mean $\\pm$ std)' if multi else '') + r' \\',
             r'\midrule']
    for name in names:
        r = rows[name]
        cells = [f"{100*r[s]['seed0']:.1f} [{100*r[s]['ci95'][0]:.1f}, {100*r[s]['ci95'][1]:.1f}]" for s in ('clean', 'pgd')]
        if multi:
            cells += [f"{100*r[s]['mean']:.1f} $\\pm$ {100*r[s]['std']:.1f}" if r[s]['std'] is not None else '--'
                      for s in ('clean', 'pgd')]
        lines.append(name + ' & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    with open(os.path.join(FIG_DIR, 'table_stats.tex'), 'w') as f:
        f.write('\n'.join(lines) + '\n')

    lines = [r'\begin{tabular}{llrrrr}', r'\toprule',
             r'Comparison & Tests & $\Delta$ acc. & $p$ & $\Delta$ PGD & $p$ \\', r'\midrule']
    for e in comps:
        c0, p0 = e['clean'][0], e['pgd'][0]
        def fmt(x):
            return f"{x['diff']:+.1f}", (f"{x['p']:.1e}" if x['p'] < 0.001 else f"{x['p']:.3f}")
        dc, pc = fmt(c0)
        dp, pp = fmt(p0)
        lines.append(f"{e['name']} & {e['tests']} & {dc} & {pc} & {dp} & {pp} \\\\")
    lines += [r'\bottomrule', r'\end{tabular}']
    with open(os.path.join(FIG_DIR, 'table_mcnemar.tex'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'\nsaved {BASE_DIR}/stats_results.json, {FIG_DIR}/table_stats.tex, {FIG_DIR}/table_mcnemar.tex')


if __name__ == '__main__':
    main()
