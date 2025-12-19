from .cifar10 import load_cifar10_train, load_cifar10_test
from .cifar100 import load_cifar100_train, load_cifar100_test
from .imagenet100 import load_imagenet100_train, load_imagenet100_test

def load_train_valid_set(dataset_name, train_transform, valid_transform, batch_size):
    if dataset_name == 'CIFAR10':
        train_loader, valid_loader = load_cifar10_train(
            train_transform, 
            valid_transform,
            batch_size = batch_size,
            valid_size = 0.2,
            random_seed = 42, 
            shuffle = False,
            num_workers = 4,
            pin_memory = True
        )
    elif dataset_name == 'CIFAR100':
        train_loader, valid_loader = load_cifar100_train(
            train_transform, 
            valid_transform,
            batch_size = batch_size,
            valid_size = 0.2,
            random_seed = 42, 
            shuffle = False,
            num_workers = 4,
            pin_memory = True
        )
    elif dataset_name == 'ImageNet100':
        train_loader, valid_loader = load_imagenet100_train(
            train_transform, 
            valid_transform,
            batch_size = batch_size,
            valid_size = 0.2,
            random_seed = 42, 
            shuffle = True,
            num_workers = 4,
            pin_memory = True
        )
    else:
        raise ValueError("Unknown dataset {}".format(dataset_name))
    return train_loader, valid_loader

def load_test_set(dataset_name, transform, batch_size):
    if dataset_name == 'CIFAR10':
        test_loader = load_cifar10_test(
            transform,
            batch_size=batch_size,
            num_workers = 4,
            pin_memory = True
        )
    elif dataset_name == 'CIFAR100':
        test_loader = load_cifar100_test(
            transform,
            batch_size=batch_size,
            num_workers = 4,
            pin_memory = True
        )
    elif dataset_name == 'ImageNet100':
        test_loader = load_imagenet100_test(
            transform,
            batch_size=batch_size,
            num_workers = 4,
            pin_memory = True
        )
    else:
        raise ValueError("Unknown dataset {}".format(dataset_name))
    return test_loader

def get_classnum(dataset_name):
    if dataset_name == 'CIFAR10':
        return 10
    elif dataset_name == 'CIFAR100':
        return 100
    elif dataset_name == 'ImageNet100':
        return 100
    else:
        raise ValueError("Unknown dataset {}".format(dataset_name))