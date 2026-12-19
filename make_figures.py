import os
import sys
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATASET = os.environ.get('DATASET', 'stl10').lower()
DEFAULT_OUT = 'outputs' if DATASET == 'stl10' else os.path.join('outputs', DATASET)
DEFAULT_FIG = 'figures' if DATASET == 'stl10' else os.path.join('figures', DATASET)
OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUT
FIG_DIR = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_FIG
os.makedirs(FIG_DIR, exist_ok=True)
F = 1.0 if DATASET == 'stl10' else 0.15
DATASET_NAME = {'stl10': 'STL-10', 'imagenette': 'Imagenette'}[DATASET]


plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'Nimbus Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 8,
    'axes.titlesize': 8,
    'axes.labelsize': 8,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'legend.fontsize': 7,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.edgecolor': '#666666',
    'axes.linewidth': 0.6,
    'xtick.color': '#444444',
    'ytick.color': '#444444',
    'axes.grid': True,
    'grid.color': '#e6e6e6',
    'grid.linewidth': 0.5,
    'lines.linewidth': 1.6,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02,
})
COL_W = 3.4 
FULL_W = 7.0

TEXT = '#191919'
TEXT_2 = '#666666'
GOOD = '#008a17'
BAD = '#d03b3b'
C = {'Scratch': '#8c8c8c', 'Scratch (10% labels)': '#bdbdbd', 'Teacher': '#3a3a3a',
     'A': '#257de0', 'B': '#f47230', 'C': '#00b894'}

MODELS = [
    ('Scratch (10% labels)', 'scratch_frac0.1',                 'Scratch (10% labels)', C['Scratch (10% labels)'], 'o'),
    ('Scratch',              f'scratch_frac{F}',                'Scratch',  C['Scratch'], 'o'),
    ('Pipeline A',           f'pipelineA_resnet50_frac{F}',     'A',        C['A'], 's'),
    ('Pipeline B (T=1)',     f'pipelineB_resnet50_T1_frac{F}',  'B (T=1)',  C['B'], '^'),
    ('Pipeline B (T=4)',     f'pipelineB_resnet50_T4_frac{F}',  'B (T=4)',  C['B'], '^'),
    ('Pipeline B (T=20)',    f'pipelineB_resnet50_T20_frac{F}', 'B (T=20)', C['B'], '^'),
    ('Control C',            f'pipelineC_resnet50_frac{F}',     'C',        C['C'], 'P'),
    ('Control B-unl',        f'pipelineBunl_resnet50_T4_frac{F}', 'B-unl',  C['B'], 'v'),
    ('Teacher (ResNet-50)',  f'teacher_resnet50_frac{F}',       'Teacher',  C['Teacher'], 'D'),
]
STYLE = {m[0]: m for m in MODELS}


def save(fig, name):
    fig.savefig(os.path.join(FIG_DIR, name + '.pdf'))
    fig.savefig(os.path.join(FIG_DIR, name + '.png'))
    plt.close(fig)
    print('saved', os.path.join(FIG_DIR, name + '.pdf'))


def load(name, out_dir=None):
    path = os.path.join(out_dir or OUT_DIR, name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def pct(ax, axis='y'):
    fmt = matplotlib.ticker.PercentFormatter(xmax=1.0, decimals=0)
    (ax.yaxis if axis == 'y' else ax.xaxis).set_major_formatter(fmt)


def tex(s):
    return s.replace('%', '\\%')


attacks = load('attack_results.json') or {}
results = {m[0]: load(f'{m[1]}_results.json') for m in MODELS}
results = {k: v for k, v in results.items() if v is not None}

def fig_tradeoff():
    eps = '2/255'
    show = ['Scratch', 'Pipeline A', 'Pipeline B (T=4)', 'Control C', 'Control B-unl', 'Teacher (ResNet-50)']
    names = [n for n in show if n in attacks]
    if not names:
        print('(skipping fig_tradeoff: no attack results)')
        return
    fig, ax = plt.subplots(figsize=(COL_W, 2.7))
    xs, ys = [], []
    for name in names:
        _, _, short_label, col, mk = STYLE[name]
        x, y = attacks[name]['clean'], attacks[name][f'PGD {eps}']
        ax.scatter(x, y, s=42 if mk != 'P' else 55, marker=mk, color=col, edgecolor='white',
                   linewidth=0.8, zorder=3, label=short_label)
        xs.append(x); ys.append(y)
    pad_x = max(0.02, (max(xs) - min(xs)) * 0.15)
    pad_y = max(0.015, (max(ys) - min(ys)) * 0.15)
    ax.set_xlim(min(xs) - pad_x, max(xs) + pad_x)
    ax.set_ylim(min(ys) - pad_y, max(ys) + pad_y)
    ax.set_xlabel('Clean accuracy')
    ax.set_ylabel(f'Robust accuracy (PGD, $\\epsilon$ = {eps})')
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.02))
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05 if max(ys) - min(ys) > 0.1 else 0.02))
    pct(ax, 'x'); pct(ax, 'y')
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3,
              handletextpad=0.3, columnspacing=1.2)
    save(fig, 'fig_tradeoff')


def fig_robust_eps():
    eps_labels = ['2/255', '4/255', '8/255']
    models = [('Scratch', C['Scratch'], 'o', '-'),
              ('Pipeline A', C['A'], 's', '-'),
              ('Pipeline B (T=4)', C['B'], '^', '-'),
              ('Teacher (ResNet-50)', C['Teacher'], 'D', '--')]
    models = [m for m in models if m[0] in attacks]
    if not models:
        print('(skipping fig_robust_eps: no attack results)')
        return
    x = np.arange(4)
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W * 0.62, 2.1), sharey=True)
    for ax, attack in zip(axes, ['FGSM', 'PGD']):
        for name, col, mk, ls in models:
            r = attacks[name]
            y = [r['clean']] + [r[f'{attack} {e}'] for e in eps_labels]
            ax.plot(x, y, color=col, marker=mk, markersize=4.5, linestyle=ls,
                    markeredgecolor='white', markeredgewidth=0.6,
                    label=name.replace(' (ResNet-50)', ''))
        ax.set_xticks(x, ['clean', '2/255', '4/255', '8/255'])
        ax.set_xlabel('$\\epsilon$ (max. change per pixel)')
        ax.set_title(attack, color=TEXT)
        ax.set_ylim(0, 0.9)
        pct(ax)
    axes[0].set_ylabel('Accuracy (1,000 test images)')
    axes[1].legend(frameon=False, loc='upper right')
    save(fig, 'fig_robust_eps')


def fig_temperature():
    temps = [1, 4, 20]
    names = [f'Pipeline B (T={t})' for t in temps]
    if not all(n in results and n in attacks for n in names):
        print('(skipping fig_temperature: needs pipeline B at T = 1, 4 and 20)')
        return
    xs = np.arange(len(temps))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULL_W * 0.75, 2.3))

    # (a) test accuracy (full test set) for each temperature, with the baselines as reference lines
    acc = [results[n]['test_acc'] for n in names]
    ax1.plot(xs, acc, color=C['B'], marker='^', markersize=5, markeredgecolor='white', markeredgewidth=0.6)
    for xi, a in zip(xs, acc):
        ax1.annotate(f'{a:.1%}', (xi, a), xytext=(0, 6), textcoords='offset points',
                     ha='center', fontsize=7, color=TEXT)
    for ref, col, ls in [('Teacher (ResNet-50)', C['Teacher'], '--'), ('Scratch', C['Scratch'], ':')]:
        if ref in results:
            v = results[ref]['test_acc']
            ax1.axhline(v, color=col, linestyle=ls, linewidth=1)
            ax1.text(-0.25, v + 0.002, ref.replace(' (ResNet-50)', ''), va='bottom', ha='left', fontsize=7, color=TEXT_2)
    ax1.set_xticks(xs, [f'T = {t}' for t in temps])
    ax1.set_xlim(-0.3, 2.3)
    refs = [results[r]['test_acc'] for r in ('Teacher (ResNet-50)', 'Scratch') if r in results]
    ax1.set_ylim(min(acc + refs) - 0.02, max(acc + refs) + 0.02)
    ax1.set_ylabel('Test accuracy')
    ax1.set_title('(a) Student accuracy', color=TEXT)
    pct(ax1)

    # (b) gradient masking check: PGD on the normal logits vs PGD on logits / T (only T > 1)
    eps = '2/255'
    t_check = [4, 20]
    w = 0.3
    xb = np.arange(len(t_check))
    normal = [attacks[f'Pipeline B (T={t})'][f'PGD {eps}'] for t in t_check]
    scaled = [attacks[f'Pipeline B (T={t})'][f'PGD logits/T {eps}'] for t in t_check]
    b1 = ax2.bar(xb - w / 2 - 0.03, normal, w, color=C['B'], label='PGD on logits')
    b2 = ax2.bar(xb + w / 2 + 0.03, scaled, w, color='white', edgecolor=C['B'], hatch='////',
                 linewidth=0.8, label='PGD on logits / T')
    for bars in (b1, b2):
        for b in bars:
            ax2.annotate(f'{b.get_height():.1%}', (b.get_x() + b.get_width() / 2, b.get_height()),
                         xytext=(0, 2), textcoords='offset points', ha='center', fontsize=6.5, color=TEXT)
    ax2.set_xticks(xb, [f'T = {t}' for t in t_check])
    ax2.set_xlim(-0.6, 1.6)
    ax2.set_ylim(0, 0.40)
    ax2.set_ylabel(f'Robust acc. (PGD, $\\epsilon$ = {eps})')
    ax2.set_title('(b) Gradient masking check', color=TEXT)
    ax2.legend(frameon=False, loc='upper center', ncol=1, bbox_to_anchor=(0.5, 1.0))
    ax2.grid(axis='x', visible=False)
    pct(ax2)
    fig.tight_layout(w_pad=2)
    save(fig, 'fig_temperature')


def fig_finetune_curves():
    runs = [('Scratch', f'scratch_frac{F}', C['Scratch'], '-'),
            ('Pipeline A', f'pipelineA_resnet50_frac{F}', C['A'], '-'),
            ('Pipeline B (T=4)', f'pipelineB_resnet50_T4_frac{F}', C['B'], '-'),
            ('Teacher (ResNet-50)', f'teacher_resnet50_frac{F}', C['Teacher'], '--')]
    runs = [r for r in runs if load(f'{r[1]}_metrics.json') is not None]
    if not runs:
        print('(skipping fig_finetune_curves: no metrics files)')
        return
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    for name, f, col, ls in runs:
        v = load(f'{f}_metrics.json')['val_acc']
        ax.plot(np.arange(1, len(v) + 1), v, color=col, linestyle=ls, linewidth=1.2,
                label=name.replace(' (ResNet-50)', ''))
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Validation accuracy')
    ax.set_ylim(0.1, 0.9)
    pct(ax)
    ax.legend(frameon=False, loc='lower right')
    save(fig, 'fig_finetune_curves')


def fig_pretext_kd():
    m = load('pretext_resnet50_metrics.json')
    k = load('pipelineA_resnet50_kd_losses.json')
    if m is None or k is None:
        print('(skipping fig_pretext_kd: missing pretext or distillation files)')
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULL_W * 0.7, 2.0))
    v = m['val_acc']
    ax1.plot(np.arange(1, len(v) + 1), v, color=TEXT, linewidth=1.4)
    ax1.axhline(0.25, color=TEXT_2, linestyle=':', linewidth=1)
    ax1.text(len(v), 0.27, 'random guessing (25%)', ha='right', va='bottom', fontsize=7, color=TEXT_2)
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Validation accuracy')
    ax1.set_ylim(0, 1); pct(ax1)
    ax1.set_title('(a) Pretext task (rotation)', color=TEXT)

    e = np.arange(1, len(k['train_kd_loss']) + 1)
    ax2.plot(e, k['train_kd_loss'], color=C['A'], linestyle=':', linewidth=1.4, label='train')
    ax2.plot(e, k['val_kd_loss'], color=C['A'], linewidth=1.4, label='validation')
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Cosine distance to teacher')
    ax2.set_ylim(0, None)
    ax2.legend(frameon=False)
    ax2.set_title('(b) Feature distillation (A)', color=TEXT)
    fig.tight_layout(w_pad=2)
    save(fig, 'fig_pretext_kd')


def write(name, lines):
    with open(os.path.join(FIG_DIR, name), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('saved', os.path.join(FIG_DIR, name))


def table_results():
    order = [n for n in STYLE if n in results]
    lines = [r'\begin{tabular}{lrrrr}', r'\toprule',
             r'Model & Params & Labels & Test acc. & PGD $2/255$ \\', r'\midrule']
    for n in order:
        r = results[n]
        robust = f"{attacks[n]['PGD 2/255'] * 100:.1f}\\%" if n in attacks else '--'
        lines.append(f"{tex(n)} & {r['num_parameters'] / 1e6:.1f}M & {r['label_frac'] * 100:g}\\% & "
                     f"{r['test_acc'] * 100:.1f}\\% & {robust} \\\\")
    lines += [r'\bottomrule', r'\end{tabular}']
    write('table_results.tex', lines)


def table_attacks():
    if not attacks:
        return
    cols = ['clean'] + [f'{a} {e}' for a in ['FGSM', 'PGD'] for e in ['2/255', '4/255', '8/255']]
    head = ' & '.join(['Model', 'Clean'] + [c.split()[0] + ' $' + c.split()[1] + '$' for c in cols[1:]])
    lines = [r'\begin{tabular}{l' + 'r' * len(cols) + '}', r'\toprule', head + r' \\', r'\midrule']
    for n in [n for n in STYLE if n in attacks]:
        lines.append(tex(n) + ' & ' + ' & '.join(f"{attacks[n][c] * 100:.1f}" for c in cols) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    write('table_attacks.tex', lines)


def table_controls():
    rows = [('Pipeline A', 'no', 'features', 'yes'),
            ('Control C', 'yes', 'features', 'yes'),
            ('Control B-unl', 'yes', 'logits', 'yes'),
            ('Pipeline B (T=4)', 'yes', 'logits', 'no')]
    rows = [r for r in rows if r[0] in results]
    if len(rows) < 2:
        print('(skipping table_controls: needs the control students)')
        return
    lines = [r'\begin{tabular}{lcccrr}', r'\toprule',
             r'Student & Teacher fine-tuned & Distills & Unlabelled data & Test acc. & PGD $2/255$ \\',
             r'\midrule']
    for n, ft, kind, unl in rows:
        robust = f"{attacks[n]['PGD 2/255'] * 100:.1f}\\%" if n in attacks else '--'
        lines.append(f"{tex(n)} & {ft} & {kind} & {unl} & {results[n]['test_acc'] * 100:.1f}\\% & {robust} \\\\")
    lines += [r'\bottomrule', r'\end{tabular}']
    write('table_controls.tex', lines)


def table_domains():
    if DATASET != 'stl10':
        return
    other = os.path.join(OUT_DIR, 'imagenette')
    if not os.path.exists(os.path.join(other, 'attack_results.json')):
        print('(skipping table_domains: run the Imagenette experiments first)')
        return
    att2 = load('attack_results.json', other)
    names = ['Scratch', 'Pipeline A', 'Pipeline B (T=4)', 'Control C', 'Control B-unl', 'Teacher (ResNet-50)']
    files2 = {m[0]: m[1].replace(f'frac{F}', 'frac0.15') for m in MODELS}
    lines = [r'\begin{tabular}{lrrrr}', r'\toprule',
             r' & \multicolumn{2}{c}{STL-10} & \multicolumn{2}{c}{Imagenette} \\',
             r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
             r'Model & Test acc. & PGD $2/255$ & Test acc. & PGD $2/255$ \\', r'\midrule']
    for n in names:
        r1, r2 = results.get(n), load(f'{files2[n]}_results.json', other)
        if r1 is None and r2 is None:
            continue
        cell = lambda r, a: (f"{r['test_acc'] * 100:.1f}\\%" if r else '--') + ' & ' + \
                            (f"{a[n]['PGD 2/255'] * 100:.1f}\\%" if a and n in a else '--')
        lines.append(f"{tex(n)} & {cell(r1, attacks)} & {cell(r2, att2)} \\\\")
    lines += [r'\bottomrule', r'\end{tabular}']
    write('table_domains.tex', lines)


def load_torch_model(model_file):
    try:
        import torch
        import config
        import data
        import evaluate_attacks
    except ImportError:
        print('(skipping model figures: PyTorch or the project code is not available here)')
        return None
    if not os.path.exists(os.path.join(config.OUTPUT_DIR, model_file)):
        print(f'(skipping model figures: {model_file} not found)')
        return None
    model = evaluate_attacks.load_model(model_file, 'resnet18')
    return model, data.get_test_set(), data.class_names()


SHORT_NAMES = {'English springer': 'springer', 'cassette player': 'cassette', 'garbage truck': 'garb. truck'}


def short(name):
    return SHORT_NAMES.get(name, name)


def fig_predictions(model_file=f'pipelineA_resnet50_frac{F}.pt', rows=3, cols=4):
    loaded = load_torch_model(model_file)
    if loaded is None:
        return
    import torch
    import config
    model, test_set, classes = loaded
    idx = np.random.default_rng(config.SEED).choice(len(test_set), rows * cols, replace=False)
    w = COL_W * 1.3          # a bit wider than one column, so long class names fit
    fig, axes = plt.subplots(rows, cols, figsize=(w, 1.05 * rows * w / cols))
    for ax, i in zip(axes.flat, idx):
        x, y = test_set[int(i)]
        with torch.no_grad():
            pred = model(x.unsqueeze(0).to(config.device)).argmax(1).item()
        ok = pred == y
        ax.imshow(x.permute(1, 2, 0).numpy())
        ax.set_title(f'label: {short(classes[y])}\npred: {short(classes[pred])}', fontsize=6,
                     color=GOOD if ok else BAD, pad=2, linespacing=1.1)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(True); s.set_color(GOOD if ok else BAD); s.set_linewidth(1.5)
    fig.tight_layout(h_pad=0.6, w_pad=0.3)
    save(fig, 'fig_predictions')


def fig_adversarial_examples(model_file=f'pipelineA_resnet50_frac{F}.pt', eps=4 / 255, n_images=3):
    loaded = load_torch_model(model_file)
    if loaded is None:
        return
    import torch
    import config
    import evaluate_attacks
    model, test_set, classes = loaded
    labels = np.asarray(getattr(test_set, 'labels', getattr(test_set, 'targets', [])))

    chosen, used_classes = [], set()
    for i in range(len(test_set)):
        if int(labels[i]) in used_classes:
            continue
        x, y = test_set[i]
        with torch.no_grad():
            if model(x.unsqueeze(0).to(config.device)).argmax(1).item() == y:
                chosen.append((x, y)); used_classes.add(y)
        if len(chosen) == n_images:
            break

    fig, axes = plt.subplots(n_images, 3, figsize=(COL_W, 1.38 * n_images))
    for row, (x, y) in enumerate(chosen):
        xb = x.unsqueeze(0).to(config.device)
        yb = torch.tensor([y], device=config.device)
        x_adv = evaluate_attacks.pgd(model, xb, yb, eps)
        with torch.no_grad():
            probs = torch.softmax(model(x_adv), 1)[0]
        pred = probs.argmax().item()
        delta = (x_adv - xb)[0]
        to_img = lambda t: t.permute(1, 2, 0).cpu().numpy().clip(0, 1)
        panels = [(to_img(x), f'clean:\n{short(classes[y])}'),
                  (to_img(delta / (2 * eps) + 0.5), f'perturbation\n($\\times${0.5 / eps:.0f})'),
                  (to_img(x_adv[0]), f'pred: {short(classes[pred])}\n({probs[pred]:.0%})')]
        for col, (img, title) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(img)
            ax.set_title(title, fontsize=6.5, color=TEXT, pad=2, linespacing=1.1)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
    for ax in axes[len(chosen):].flat:
        ax.set_visible(False)
    fig.tight_layout(h_pad=0.8, w_pad=0.4)
    save(fig, 'fig_adversarial_examples')


if __name__ == '__main__':
    print(f'Dataset: {DATASET_NAME} | reading {OUT_DIR} | saving to {FIG_DIR}')
    fig_tradeoff()
    fig_robust_eps()
    fig_temperature()
    fig_finetune_curves()
    fig_pretext_kd()
    table_results()
    table_attacks()
    table_controls()
    table_domains()
    fig_predictions()
    fig_adversarial_examples()
