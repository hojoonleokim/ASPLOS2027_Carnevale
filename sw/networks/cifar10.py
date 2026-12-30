"""CIFAR-10."""

from itertools import islice
from pathlib import Path

import torch
from torchvision import datasets, transforms

SW = Path(__file__).resolve().parents[1]
CHECKPOINT = SW / "models/resnet20_cifar10.pt"


def cifar10(train):
    crop = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()] if train else []
    normalize = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2471, 0.2435, 0.2616))
    transform = transforms.Compose([transforms.ToTensor(), *crop, normalize])
    return datasets.CIFAR10(SW / "data/CIFAR10", train, transform, download=True)


def test_batches(images, batch):
    """Batches of a fixed subset of the test set"""
    data = cifar10(False)
    subset = torch.randperm(len(data), generator=torch.Generator().manual_seed(815))[:images].sort()[0]
    return list(torch.utils.data.DataLoader(data, batch, sampler=subset.tolist(), drop_last=True))


def training_batches(steps, batch, seed):
    """Random batches of the training set with one-hot labels"""
    generator = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(cifar10(True), batch, shuffle=True, generator=generator, drop_last=True)
    return [(x.cuda(), torch.nn.functional.one_hot(y, 10).float().cuda()) for x, y in islice(loader, steps)]
