import os
import sys
import json

import torch

import config
import data
import networks
import train


def main(label_frac=1.0, num_epochs=config.EPOCHS):

    run_name = f'scratch_frac{label_frac}'
    print(f'===== {run_name} =====')

    torch.manual_seed(config.TRAIN_SEED)

    train_loader, val_loader, test_loader = data.get_labelled_loaders(label_frac=label_frac)
    print(f'{len(train_loader.dataset)} train images, {len(val_loader.dataset)} val images')

    model = networks.build_model('resnet18', num_classes=config.NUM_CLASSES)
    print(f'ResNet-18: {networks.count_parameters(model):,} parameters')

    model_path = os.path.join(config.OUTPUT_DIR, f'{run_name}.pt')
    metrics = train.train_supervised(model, train_loader, val_loader,
                                     num_epochs=num_epochs,
                                     save_path=model_path,
                                     title=run_name)

    model.load_state_dict(torch.load(model_path, map_location=config.device))
    test_loss, test_acc = train.evaluate_model(model, test_loader)
    print(f'TEST accuracy ({run_name}): {test_acc:.1%}')

    metrics.save(os.path.join(config.OUTPUT_DIR, f'{run_name}_metrics.json'))
    metrics.plot(title=run_name, save_path=os.path.join(config.OUTPUT_DIR, f'{run_name}_curves.png'))

    results = {'run': run_name,
               'label_frac': label_frac,
               'num_epochs': num_epochs,
               'best_val_acc': metrics.best_val_acc,
               'test_acc': test_acc,
               'num_parameters': networks.count_parameters(model)}
    with open(os.path.join(config.OUTPUT_DIR, f'{run_name}_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    return model, metrics


if __name__ == '__main__':
    label_frac = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    main(label_frac=label_frac)