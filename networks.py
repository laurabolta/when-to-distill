# ResNet backbones (from torchvision) + a classification head.

import torch
from torch import nn
from torchvision import models

import config


class Normalise(nn.Module):
    def __init__(self, mean=config.NORM_MEAN, std=config.NORM_STD):
        super().__init__()
        self.mean = mean
        self.std = std

    def forward(self, x):
        return (x - self.mean) / self.std


class ResNetBackbone(nn.Module):
    #A torchvision ResNet WITHOUT its last layer (the 1000-class ImageNet classifier)
    #Input: images (batch, 3, 96, 96) with values in [0, 1]
    #Output: feature vectors (batch, num_features)
    def __init__(self, name='resnet18'):
        super().__init__()

        # weights=None -> random weights, trained from scratch (NOT ImageNet-pretrained)
        if name == 'resnet18':
            resnet = models.resnet18(weights=None)
        elif name == 'resnet34':
            resnet = models.resnet34(weights=None)   # backup teacher if compute is short
        elif name == 'resnet50':
            resnet = models.resnet50(weights=None)
        else:
            raise ValueError(f'Unknown backbone name: {name}')

        # size of the feature vector that goes into the last layer (512 for ResNet-18, 2048 for ResNet-50)
        self.num_features = resnet.fc.in_features

        # replace the last layer with "do nothing", so the ResNet outputs the features directly
        resnet.fc = nn.Identity()

        self.normalise = Normalise()
        self.resnet = resnet

    def forward(self, x):
        x = self.normalise(x)
        x = self.resnet(x)   # shape (batch, num_features)
        return x


class ClassifierHead(nn.Module):
    def __init__(self, input_size: int, num_classes: int):
        super().__init__()
        self.classifier = nn.Linear(input_size, num_classes)

    def forward(self, x):
        return self.classifier(x)


def build_model(backbone_name='resnet18', num_classes=config.NUM_CLASSES):
    #Creates a full model = backbone + head
    #model[0] is the backbone, model[1] is the head
    backbone = ResNetBackbone(backbone_name)
    head = ClassifierHead(backbone.num_features, num_classes)
    model = nn.Sequential(backbone, head)
    return model.to(config.device)


def count_parameters(model):
    #Total number of params of a model
    return sum(p.numel() for p in model.parameters())