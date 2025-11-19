import os
import copy
from tqdm import tqdm
import json
from loguru import logger

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from src.datasets import load_train_valid_set, get_classnum
from src.models import *
from src.utils.get_conf_threshold import get_conf_threshold


def train_epoch(model, dataloader, optimizer, criterion, device, epoch, scheduler=None, enable_tqdm=False):
    model.train()
    exits_num = model.exits_num
    running_loss = 0.0
    correct = torch.zeros(exits_num)
    total = 0
    
    if enable_tqdm:
        pbar = tqdm(dataloader, desc=f'Training Epoch {epoch}')
    else:
        pbar = dataloader
    for inputs, labels in pbar:
        inputs, labels = inputs.to(device), labels.to(device)
        batch_size = inputs.shape[0]
        optimizer.zero_grad()
        outputs = model.forward_train(inputs)
        outputs = [outputs[:, _, :] for _ in range(outputs.shape[1])]
        
        loss = 0
        for output in outputs:
            loss += criterion(output, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * batch_size
        total += batch_size
        for exit_id, output in enumerate(outputs):
            _, predicted = torch.max(output.data, 1)
            correct[exit_id] += (predicted == labels).sum().item()
            
        if enable_tqdm:
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Accuracy': f'{100 * correct.mean() / total:.2f}%'
            })
    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = 100 * correct / total
    
    if scheduler is not None:
        scheduler.step()
    
    logger.info(f"Epoch {epoch} Loss: {epoch_loss:.4f} Accuracy: {epoch_acc.mean().item():.2f}%")
    logger.debug(epoch_acc)
    return epoch_loss, epoch_acc


def eval(model, dataloader, device, epoch, enable_tqdm=False):
    model.eval()
    exits_num = model.exits_num
    correct = torch.zeros(exits_num)
    conf_acc = [[] for _ in range(exits_num)]
    total = 0
    
    if enable_tqdm:
        pbar = tqdm(dataloader, desc=f'Testing Epoch {epoch}')
    else:
        pbar = dataloader
    for inputs, labels in pbar:
        inputs, labels = inputs.to(device), labels.to(device)
        batch_size = inputs.shape[0]
        outputs = model.forward_train(inputs)
        outputs = [outputs[:, _, :] for _ in range(outputs.shape[1])]

        total += batch_size
        for exit_id, output in enumerate(outputs):
            _, predicted = torch.max(output.data, 1)
            correct[exit_id] += (predicted == labels).sum().item()
            for i, (predict, label) in enumerate(zip(predicted, labels)):
                conf_acc[exit_id].append((float(max(F.softmax(output.data[i], dim=0).cpu())), bool(predict == label)))
            
        if enable_tqdm:
            pbar.set_postfix({
                'Accuracy': f'{100 * correct.mean() / total:.2f}%'
            })
    epoch_acc = 100 * correct / total
    
    logger.info(f"Epoch {epoch} Accuracy: {epoch_acc.mean().item():.2f}%")
    logger.debug(epoch_acc)
    return epoch_acc, conf_acc


if __name__ == '__main__':
    model_name = 'Resnet34'
    # model_name = 'vit_b16_244'
    # model_name = 'SqueezeNet1_0'
    dataset_name = 'CIFAR10'
    device = 'cuda'
    DEBUG = False
    batch_size = 128
    save_weights_dir = './weights/CIFAR10/{}'.format(model_name)
    if not os.path.exists(save_weights_dir):
        os.mkdir(save_weights_dir)
    
    # Load model
    model, transform_train, transform_test = load_model(
        model_name = model_name,
        num_classes = get_classnum(dataset_name)
    )
    
    # Load dataset
    train_loader, valid_loader = load_train_valid_set(
        dataset_name = dataset_name,
        train_transform = transform_train,
        valid_transform=transform_test,
        batch_size = batch_size
    )
    
    # Freeze the backbone
    for name, param in model.named_parameters():
        if 'exit_heads' not in name:
            param.requires_grad = False
    for name, param in model.exit_heads.named_parameters():
        param.requires_grad = True
    
    # Check
    if DEBUG:
        for name, param in model.named_parameters():
            logger.debug(f"{name}: {param.requires_grad}")
    
    
    # Training configurations
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(filter(lambda p: p.requires_grad, model.parameters()), lr=0.01, momentum=0.9)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.6)
    
    num_epochs = 50
    exits_num = model.exits_num
    
    best_test_acc = torch.zeros(exits_num)
    saved_exits = copy.deepcopy(model.exit_heads)
    
    model = model.to(device)
    for epoch in range(num_epochs):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device, epoch, scheduler, enable_tqdm=True)
        valid_acc, _ = eval(model, valid_loader, device, epoch, enable_tqdm=True)
        # if epoch % 5 == 0:
        #     torch.save(model.state_dict(), os.path.join('./model/vit', f'vit_{epoch}.pth'))
        for exit_id in range(exits_num):
            if best_test_acc[exit_id] < valid_acc[exit_id]:
                best_test_acc[exit_id] = valid_acc[exit_id]
                saved_exits[exit_id].load_state_dict(model.exit_heads[exit_id].state_dict())
        if epoch % 5 == 0:
            torch.save(saved_exits.state_dict(), os.path.join(save_weights_dir, f'exits_best_epoch{epoch}_meanacc{best_test_acc.mean().item():.2f}.pth'))
        print("")
        
    torch.save(saved_exits.state_dict(), os.path.join(save_weights_dir, f'best_exits.pth'))    
    model.exit_heads.load_state_dict(saved_exits.state_dict())
    valid_acc, conf_acc = eval(model, valid_loader, device, "Calculating Threshold", enable_tqdm=True)
    threshold = get_conf_threshold(conf_acc, acc_threshold=0.8, enable_tqdm=True)
    logger.debug("Thresholds are : {}".format(threshold))
    with open(os.path.join(save_weights_dir, 'threshold.jsonl'), 'w') as f:
        json.dump(threshold, f, indent=4)