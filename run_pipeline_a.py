import os
import sys
import json
import time

if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')

import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

import config
import data
import networks
import train


#settings for the feature distillation step
KD_EPOCHS = 20 
NUM_UNLABELED = 30000 
NUM_VAL_IMAGES = 5000 


def get_unlabeled_loaders(num_images=NUM_UNLABELED, num_val=NUM_VAL_IMAGES):
    unlabeled_aug, unlabeled_plain = data.get_unlabeled_pool()
    train_idx, val_idx = data.split_unlabeled(len(unlabeled_aug), num_images, num_val)

    train_loader = DataLoader(Subset(unlabeled_aug, train_idx), batch_size=config.BATCH_SIZE,
                              shuffle=True, num_workers=config.NUM_WORKERS, pin_memory=True,
                              drop_last=True)
    val_loader = DataLoader(Subset(unlabeled_plain, val_idx), batch_size=config.BATCH_SIZE,
                            shuffle=False, num_workers=config.NUM_WORKERS, pin_memory=True)
    return train_loader, val_loader


def feature_kd_loss(student_feats, teacher_feats):
    s = F.normalize(student_feats.float(), dim=1)
    t = F.normalize(teacher_feats.float(), dim=1)
    cosine_similarity = (s * t).sum(dim=1)
    return (1 - cosine_similarity).mean()


def evaluate_feature_kd(student_backbone, projector, teacher_backbone, loader):
    student_backbone.eval()
    projector.eval()
    losses = []
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(config.device)
            loss = feature_kd_loss(projector(student_backbone(x)), teacher_backbone(x))
            losses.append(loss.item())
    return float(np.mean(losses))


def train_feature_kd(student_backbone, projector, teacher_backbone,
                     train_loader, val_loader, num_epochs, save_path,
                     lr=config.LR, l2_reg=config.WEIGHT_DECAY, use_amp=True):

    #teavher frozen
    params = list(student_backbone.parameters()) + list(projector.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=l2_reg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_epochs)

    use_amp = use_amp and torch.cuda.is_available()
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    teacher_backbone.eval()
    train_losses, val_losses = [], []
    best_val_loss = float('inf')

    print(f'Feature distillation for {num_epochs} epochs ({len(train_loader)} batches per epoch)')

    for e in range(num_epochs):
        start_time = time.time()
        student_backbone.train()
        projector.train()
        batch_losses = []

        for x, _ in train_loader:
            x = x.to(config.device)

            #no gradients for teavher
            with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
                teacher_feats = teacher_backbone(x)

            opt.zero_grad()
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
                student_feats = projector(student_backbone(x)) #linear layer
                loss = feature_kd_loss(student_feats, teacher_feats)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            batch_losses.append(loss.item())

        scheduler.step()

        train_loss = float(np.mean(batch_losses))
        val_loss = evaluate_feature_kd(student_backbone, projector, teacher_backbone, val_loader)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            torch.save({'backbone': student_backbone.state_dict(),
                        'projector': projector.state_dict()}, save_path)

        print(f'epoch:{e:>3} | kd loss: {train_loss:.3f} | {val_loss:.3f} '
              f'({time.time() - start_time:.0f}s){" <- best" if is_best else ""}')

    print(f'Best validation distillation loss: {best_val_loss:.3f}')
    return train_losses, val_losses


def plot_kd_losses(train_losses, val_losses, title, save_path):
    epochs = np.arange(1, len(train_losses) + 1)
    plt.figure(figsize=(6, 4))
    plt.plot(epochs, train_losses, linestyle=':', c='tab:orange', label='train kd loss')
    plt.plot(epochs, val_losses, c='tab:orange', label='val kd loss')
    plt.xlabel('Epoch'); plt.ylabel('Cosine distance to teacher'); plt.legend()
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()


def main(label_frac=1.0, teacher_name='resnet50', kd_epochs=KD_EPOCHS,
         num_unlabeled=NUM_UNLABELED, finetune_epochs=config.EPOCHS, redo_kd=False, teacher='pretext'):

    if teacher == 'pretext':
        run_name = f'pipelineA_{teacher_name}_frac{label_frac}'
        kd_name = f'pipelineA_{teacher_name}_kd'
    elif teacher == 'finetuned':
        run_name = f'pipelineC_{teacher_name}_frac{label_frac}'
        kd_name = f'pipelineC_{teacher_name}_frac{label_frac}_kd'
    else:
        raise ValueError("teacher must be 'pretext' or 'finetuned'")
    print(f'===== {run_name} ({config.DATASET}) =====')

    if not torch.cuda.is_available() and torch.backends.mps.is_available(): #mac sorry agus
        config.device = torch.device('mps')
    print(f'Device: {config.device}')

    torch.manual_seed(config.TRAIN_SEED)

    if teacher == 'pretext':
        teacher_path = os.path.join(config.OUTPUT_DIR, f'pretext_{teacher_name}.pt')
        teacher_classes = 4 
        hint = 'Run run_pretext.py first.'
    else:
        teacher_path = os.path.join(config.OUTPUT_DIR, f'teacher_{teacher_name}_frac{label_frac}.pt')
        teacher_classes = config.NUM_CLASSES 
        hint = f'Run run_pipeline_b.py {label_frac} first (it fine-tunes the teacher).'
    if not os.path.exists(teacher_path):
        raise FileNotFoundError(f'{teacher_path} not found. {hint}')

    teacher_model = networks.build_model(teacher_name, num_classes=teacher_classes)
    teacher_model.load_state_dict(torch.load(teacher_path, map_location=config.device))
    teacher_model = teacher_model.to(config.device)
    teacher_backbone = teacher_model[0] 
    for p in teacher_backbone.parameters():
        p.requires_grad = False 
    teacher_backbone.eval()
    print(f'Loaded teacher from {teacher_path}')

    student = networks.build_model('resnet18', num_classes=config.NUM_CLASSES).to(config.device)
    student_backbone = student[0]
    projector = nn.Linear(student_backbone.num_features, teacher_backbone.num_features).to(config.device)

    kd_path = os.path.join(config.OUTPUT_DIR, f'{kd_name}.pt')
    if os.path.exists(kd_path) and not redo_kd:
        print(f'Loading the distilled student from {kd_path} (set redo_kd=True to train it again)')
        checkpoint = torch.load(kd_path, map_location=config.device)
        student_backbone.load_state_dict(checkpoint['backbone'])
    else:
        kd_train_loader, kd_val_loader = get_unlabeled_loaders(num_images=num_unlabeled)
        print(f'{len(kd_train_loader.dataset)} unlabeled train images, '
              f'{len(kd_val_loader.dataset)} unlabeled val images')

        kd_train_losses, kd_val_losses = train_feature_kd(student_backbone, projector, teacher_backbone,
                                                          kd_train_loader, kd_val_loader,
                                                          num_epochs=kd_epochs, save_path=kd_path)
        checkpoint = torch.load(kd_path, map_location=config.device)
        student_backbone.load_state_dict(checkpoint['backbone'])

        with open(os.path.join(config.OUTPUT_DIR, f'{kd_name}_losses.json'), 'w') as f:
            json.dump({'train_kd_loss': kd_train_losses, 'val_kd_loss': kd_val_losses}, f)
        plot_kd_losses(kd_train_losses, kd_val_losses, title=f'{run_name}: feature distillation ({teacher_name} -> resnet18)',
                       save_path=os.path.join(config.OUTPUT_DIR, f'{kd_name}_curves.png'))

    del teacher_model, teacher_backbone
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    student = nn.Sequential(student_backbone,
                            networks.ClassifierHead(student_backbone.num_features, config.NUM_CLASSES)).to(config.device)

    train_loader, val_loader, test_loader = data.get_labelled_loaders(label_frac=label_frac)
    print(f'{len(train_loader.dataset)} labelled train images, {len(val_loader.dataset)} val images')

    model_path = os.path.join(config.OUTPUT_DIR, f'{run_name}.pt')
    metrics = train.train_supervised(student, train_loader, val_loader,
                                     num_epochs=finetune_epochs,
                                     save_path=model_path,
                                     title=run_name)

    student.load_state_dict(torch.load(model_path, map_location=config.device))
    test_loss, test_acc = train.evaluate_model(student, test_loader)
    print(f'TEST accuracy ({run_name}): {test_acc:.1%}')

    metrics.save(os.path.join(config.OUTPUT_DIR, f'{run_name}_metrics.json'))
    metrics.plot(title=run_name, save_path=os.path.join(config.OUTPUT_DIR, f'{run_name}_curves.png'))

    results = {'run': run_name,
               'teacher': teacher_name,
               'teacher_type': teacher,
               'label_frac': label_frac,
               'kd_epochs': kd_epochs,
               'num_unlabeled_images': num_unlabeled,
               'finetune_epochs': finetune_epochs,
               'best_val_acc': metrics.best_val_acc,
               'test_acc': test_acc,
               'num_parameters': networks.count_parameters(student)}
    with open(os.path.join(config.OUTPUT_DIR, f'{run_name}_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    return student, metrics


if __name__ == '__main__':
    label_frac = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    teacher = sys.argv[2] if len(sys.argv) > 2 else 'pretext'
    main(label_frac=label_frac, teacher=teacher)
