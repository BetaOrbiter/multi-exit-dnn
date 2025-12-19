import torch.utils.data
import torchvision
from torchvision import datasets, transforms
import numpy as np
from torch.utils.data.sampler import SubsetRandomSampler

def load_imagenet100_train(train_transform, valid_transform, batch_size=128, valid_size=0.1, random_seed=42, shuffle=False, **kwargs):
    train_ratio = 0.9
    trainset = datasets.ImageFolder(
        root="./data/ImageNet_100/train",
        transform=train_transform
    )
    valset = datasets.ImageFolder(
        root="./data/ImageNet_100/train",
        transform=valid_transform
    )
    
    num_train = len(trainset)
    indices = list(range(num_train))
    split = int(np.floor(valid_size * num_train))

    if shuffle:
        np.random.seed(random_seed)
        np.random.shuffle(indices)
    
    train_idx, valid_idx = indices[split:], indices[:split]
    train_sampler = SubsetRandomSampler(train_idx)
    valid_sampler = SubsetRandomSampler(valid_idx)
    
    train_loader = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, sampler=train_sampler,
        **kwargs
    )
    valid_loader = torch.utils.data.DataLoader(
        valset, batch_size=batch_size, sampler=valid_sampler,
        **kwargs
    )
    
    return train_loader, valid_loader

def load_imagenet100_test(transform, batch_size=128, valid_size=0.1, random_seed=42, shuffle=False, **kwargs):
    testset = datasets.ImageFolder(
        root="./data/ImageNet_100/val",
        transform=transform
    )
    test_loader = torch.utils.data.DataLoader(
        testset,
        batch_size=batch_size,
        **kwargs
    )
    return test_loader
