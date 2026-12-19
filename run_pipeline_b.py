import os
import sys
import json
import time

import numpy as np

if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')

import torch
from torch import nn
import torch.nn.functional as F

import config
import data
import networks
import train
import run_pipeline_a

TEMPERATURE = 4
ALPHA = 0.9 


def temperature_softmax(x, T):
    """applies softmax over channel dimension
    after re-scaling by chosen temperature arg T"""
    return F.softmax(x / T, dim=1)


def distillation_output_loss(student_pred, teacher_pred, temperature):
    teacher_temp_probs = temperature_softmax(teacher_pred.float(), temperature)
    #log_softmax instead of torch.log(temperature_softmax(...) avoids log(0)=-inf (error)
    student_log_probs = F.log_softmax(student_pred.float() / temperature, dim=1)
    return F.kl_div(student_log_probs, teacher_temp_probs, reduction='batchmean') * temperature**2


def distil_model(student, teacher, train_loader, val_loader, num_epochs,
                 temperature=TEMPERATURE, alpha=ALPHA,
                 lr=config.LR, l2_reg=config.WEIGHT_DECAY,
                 save_path=None, title='', use_amp=True):

    loss_func = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=l2_reg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_epochs)

    use_amp = use_amp and torch.cuda.is_available()
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    metrics = train.TrainingMetrics()
    best_val_acc = -1.0

    print(f'Distilling {title} for {num_epochs} epochs (T = {temperature}, alpha = {alpha})')

    for e in range(num_epochs):
        start_time = time.time()
        student.train()
        teacher.eval()

        for x, y in train_loader:
            x, y = x.to(config.device), y.to(config.device)

            with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
                teacher_pred = teacher(x)

            opt.zero_grad()
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
                student_pred = student(x)
                hard_loss = loss_func(student_pred, y)
            soft_loss = distillation_output_loss(student_pred, teacher_pred, temperature)
            total_loss = (alpha * soft_loss) + ((1 - alpha) * hard_loss)

            scaler.scale(total_loss).backward()
            scaler.step(opt)
            scaler.update()

            metrics.log_train(loss=hard_loss.item(), acc=train.top1_acc(student_pred, y),
                              extra_loss=soft_loss.item())

        scheduler.step()

        val_loss, val_acc = train.evaluate_model(student, val_loader, loss_func)
        metrics.log_val(loss=val_loss, acc=val_acc)

        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
            if save_path is not None:
                torch.save(student.state_dict(), save_path)

        print(f'epoch:{e:>3} | loss: {metrics.epoch_train_loss:.2f} | {val_loss:.2f} '
              f'acc: {metrics.epoch_train_acc:.1%} | {val_acc:.1%} '
              f'({time.time() - start_time:.0f}s){" <- best" if is_best else ""}')

    print(f'Best validation accuracy ({title}): {best_val_acc:.1%}')
    return metrics


def distil_unlabeled(student, teacher, train_loader, val_loader, num_epochs,
                     temperature=TEMPERATURE, lr=config.LR, l2_reg=config.WEIGHT_DECAY,
                     save_path=None, use_amp=True):
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=l2_reg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_epochs)
    use_amp = use_amp and torch.cuda.is_available()
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    teacher.eval()
    train_losses, val_losses = [], []
    best_val_loss = float('inf')

    print(f'Logit distillation on unlabelled images for {num_epochs} epochs (T = {temperature})')
    for e in range(num_epochs):
        start_time = time.time()
        student.train()
        batch_losses = []
        for x, _ in train_loader:
            x = x.to(config.device)
            with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
                teacher_pred = teacher(x)
            opt.zero_grad()
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
                student_pred = student(x)
            loss = distillation_output_loss(student_pred, teacher_pred, temperature)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            batch_losses.append(loss.item())
        scheduler.step()

        student.eval()
        v = []
        with torch.no_grad():
            for x, _ in val_loader:
                x = x.to(config.device)
                v.append(distillation_output_loss(student(x), teacher(x), temperature).item())
        train_losses.append(float(np.mean(batch_losses)))
        val_losses.append(float(np.mean(v)))

        is_best = val_losses[-1] < best_val_loss
        if is_best:
            best_val_loss = val_losses[-1]
            if save_path is not None:
                torch.save(student.state_dict(), save_path)
        print(f'epoch:{e:>3} | soft loss: {train_losses[-1]:.3f} | {val_losses[-1]:.3f} '
              f'({time.time() - start_time:.0f}s){" <- best" if is_best else ""}')

    print(f'Best validation soft loss: {best_val_loss:.3f}')
    return train_losses, val_losses


def get_finetuned_teacher(teacher_name, label_frac, train_loader, val_loader, test_loader,
                          num_epochs, redo_teacher=False):
d
    pretext_path = os.path.join(config.OUTPUT_DIR, f'pretext_{teacher_name}.pt')
    if not os.path.exists(pretext_path):
        raise FileNotFoundError(f'{pretext_path} not found. Run run_pretext.py first.')
    pretext_model = networks.build_model(teacher_name, num_classes=4)
    pretext_model.load_state_dict(torch.load(pretext_path, map_location=config.device))

    backbone = pretext_model[0]
    teacher = nn.Sequential(backbone,
                            networks.ClassifierHead(backbone.num_features, config.NUM_CLASSES)).to(config.device)

    teacher_name_run = f'teacher_{teacher_name}_frac{label_frac}'
    teacher_path = os.path.join(config.OUTPUT_DIR, f'{teacher_name_run}.pt')

    if os.path.exists(teacher_path) and not redo_teacher:
        print(f'Loading the fine-tuned teacher from {teacher_path} (set redo_teacher=True to train it again)')
        teacher.load_state_dict(torch.load(teacher_path, map_location=config.device))
    else:
        metrics = train.train_supervised(teacher, train_loader, val_loader,
                                         num_epochs=num_epochs, save_path=teacher_path,
                                         title=teacher_name_run)
        teacher.load_state_dict(torch.load(teacher_path, map_location=config.device))

        _, test_acc = train.evaluate_model(teacher, test_loader)
        print(f'TEST accuracy ({teacher_name_run}): {test_acc:.1%}')
        metrics.save(os.path.join(config.OUTPUT_DIR, f'{teacher_name_run}_metrics.json'))
        metrics.plot(title=teacher_name_run,
                     save_path=os.path.join(config.OUTPUT_DIR, f'{teacher_name_run}_curves.png'))
        results = {'run': teacher_name_run,
                   'label_frac': label_frac,
                   'num_epochs': num_epochs,
                   'best_val_acc': metrics.best_val_acc,
                   'test_acc': test_acc,
                   'num_parameters': networks.count_parameters(teacher)}
        with open(os.path.join(config.OUTPUT_DIR, f'{teacher_name_run}_results.json'), 'w') as f:
            json.dump(results, f, indent=2)

    for p in teacher.parameters():
        p.requires_grad = False
    teacher.eval()
    return teacher


def main(label_frac=1.0, temperature=TEMPERATURE, alpha=ALPHA, teacher_name='resnet50',
         num_epochs=config.EPOCHS, redo_teacher=False, use_unlabeled=False,
         kd_epochs=run_pipeline_a.KD_EPOCHS, num_unlabeled=run_pipeline_a.NUM_UNLABELED):

    prefix = 'pipelineBunl' if use_unlabeled else 'pipelineB'
    run_name = f'{prefix}_{teacher_name}_T{temperature}_frac{label_frac}'
    print(f'===== {run_name} ({config.DATASET}) =====')

    if not torch.cuda.is_available() and torch.backends.mps.is_available():
        config.device = torch.device('mps')
    print(f'Device: {config.device}')

    torch.manual_seed(config.TRAIN_SEED)

    train_loader, val_loader, test_loader = data.get_labelled_loaders(label_frac=label_frac)
    print(f'{len(train_loader.dataset)} train images, {len(val_loader.dataset)} val images')

    teacher = get_finetuned_teacher(teacher_name, label_frac, train_loader, val_loader, test_loader,
                                    num_epochs=num_epochs, redo_teacher=redo_teacher)

    student = networks.build_model('resnet18', num_classes=config.NUM_CLASSES)

    if use_unlabeled:
        kd_path = os.path.join(config.OUTPUT_DIR, f'{run_name}_kd.pt')
        kd_train_loader, kd_val_loader = run_pipeline_a.get_unlabeled_loaders(num_images=num_unlabeled)
        print(f'{len(kd_train_loader.dataset)} unlabeled train images, {len(kd_val_loader.dataset)} unlabeled val images')
        kd_train, kd_val = distil_unlabeled(student, teacher, kd_train_loader, kd_val_loader,
                                            num_epochs=kd_epochs, temperature=temperature, save_path=kd_path)
        student.load_state_dict(torch.load(kd_path, map_location=config.device))   # best epoch
        with open(os.path.join(config.OUTPUT_DIR, f'{run_name}_kd_losses.json'), 'w') as f:
            json.dump({'train_soft_loss': kd_train, 'val_soft_loss': kd_val}, f)

    model_path = os.path.join(config.OUTPUT_DIR, f'{run_name}.pt')
    metrics = distil_model(student, teacher, train_loader, val_loader,
                           num_epochs=num_epochs, temperature=temperature, alpha=alpha,
                           save_path=model_path, title=run_name)

    student.load_state_dict(torch.load(model_path, map_location=config.device))
    test_loss, test_acc = train.evaluate_model(student, test_loader)
    print(f'TEST accuracy ({run_name}): {test_acc:.1%}')

    metrics.save(os.path.join(config.OUTPUT_DIR, f'{run_name}_metrics.json'))
    metrics.plot(title=run_name, save_path=os.path.join(config.OUTPUT_DIR, f'{run_name}_curves.png'))

    results = {'run': run_name,
               'teacher': teacher_name,
               'label_frac': label_frac,
               'temperature': temperature,
               'alpha': alpha,
               'use_unlabeled': use_unlabeled,
               'num_epochs': num_epochs,
               'best_val_acc': metrics.best_val_acc,
               'test_acc': test_acc,
               'num_parameters': networks.count_parameters(student)}
    with open(os.path.join(config.OUTPUT_DIR, f'{run_name}_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    return student, metrics


if __name__ == '__main__':
    label_frac = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    temperature = int(sys.argv[2]) if len(sys.argv) > 2 else TEMPERATURE
    use_unlabeled = len(sys.argv) > 3 and sys.argv[3] == 'unl'
    main(label_frac=label_frac, temperature=temperature, use_unlabeled=use_unlabeled)
