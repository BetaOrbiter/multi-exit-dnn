import os
import json
import argparse
from tqdm import tqdm

import torch
import torch.nn.functional as F

from src.datasets import load_train_valid_set, load_test_set, get_classnum
from src.utils.get_conf_threshold import get_conf_threshold
from src.models import *

def get_arguments():
    parser = argparse.ArgumentParser()
    
    # Models
    parser.add_argument('--model', default='Resnet34', type=str,
                        choices=['SqueezeNet1_0', 'vit_b16_244', 'Resnet34', 
                                 'InceptionV3', 'InceptionV4', 'InceptionResNetV2',
                                 'DenseNet121', 'MobileNetV2'])
    
    # Datasets
    parser.add_argument('--dataset', default='CIFAR10', 
                        choices=['CIFAR10', 'CIFAR100'])
    
    # Multi exits network parameters 
    parser.add_argument('--acc_thre', default=0.7, type=float,
                        help='The accuracy threshold when calculating the confidence threshold')
    parser.add_argument('--early_exit_filter', action='store_true')
    
    # Inference Parameters
    parser.add_argument('--batch_size', default=64, type=int)
    parser.add_argument('--num_workers', default=4, type=int)
    
    parser.add_argument('--device', default='cuda', type=str)
    parser.add_argument('--mute_tqdm', action='store_true')
    parser.add_argument('--regenerate_thre', action='store_true')
    
    return parser.parse_args()


def test(model, dataloader, threshold, device, enable_tqdm = False):
    model = model.to(device)
    model.eval()
    exits_num = model.exits_num
    correct = torch.zeros(exits_num)
    correct_exits = [0 for _ in range(exits_num)]
    exit_count = [0 for _ in range(exits_num)]
    conf_acc = [[] for _ in range(exits_num)]
    total = 0
    
    if enable_tqdm:
        pbar = tqdm(dataloader, desc=f'Testing')
    else:
        pbar = dataloader
    for inputs, labels in pbar:
        with torch.no_grad():
            inputs, labels = inputs.to(device), labels.to(device)
            batch_size = inputs.shape[0]
            outputs = model.forward_train(inputs).detach()
            outputs_exits = [outputs[:, _, :] for _ in range(outputs.shape[1])]
        
        # Calculate early exits
        for output, label in zip(outputs, labels):
            for exit_id in range(exits_num):
                output_exit = output[exit_id]
                conf = float(max(F.softmax(output_exit, dim=0).cpu()))
                # Early exit
                if conf > threshold[exit_id] or exit_id == exits_num-1:
                    _, predicted = torch.max(output_exit, 0)
                    exit_count[exit_id] += 1
                    if predicted == label:
                        correct_exits[exit_id] += 1
        
        total += batch_size
        for exit_id, output in enumerate(outputs_exits):
            _, predicted = torch.max(output.data, 1)
            correct[exit_id] += (predicted == labels).sum().item()
            for i, (predict, label) in enumerate(zip(predicted, labels)):
                conf_acc[exit_id].append((float(max(F.softmax(output.data[i], dim=0).cpu())), bool(predict == label)))
            
        if enable_tqdm:
            pbar.set_postfix({
                'Accuracy': f'{100 * correct.mean() / total:.2f}%'
            })
    epoch_acc = 100 * correct / total
    
    early_exit_acc_total = 1.0*sum(correct_exits) / total
    early_exit_acc = [1.0*correct_exits[i]/max(exit_count[i], 0.5) for i in range(exits_num)]
    early_exit_rate = [1.0*exit_count[i]/total for i in range(exits_num)]
    return epoch_acc, conf_acc, early_exit_acc, early_exit_rate, early_exit_acc_total

if __name__ == '__main__':
    args = get_arguments()
    
    # 自动拼接 weight_dir
    weight_dir = f'./weights/{args.dataset}/{args.model}'
    
    # Load model
    model, transform_train, transform_test = load_model(
        model_name = args.model,
        num_classes = get_classnum(args.dataset)
    )
    
    # Load weight
    exits_weight_path = os.path.join(weight_dir, 'best_exits.pth')
    
    exits_weight = torch.load(exits_weight_path)
    model.exit_heads.load_state_dict(exits_weight)
    
    if not args.regenerate_thre:
        threshold_path = os.path.join(weight_dir, 'threshold.jsonl')
        with open(threshold_path, 'r') as f:
            threshold = json.load(f)
        
    # Load dataloader
    train_loader, valid_loader = load_train_valid_set(
        dataset_name = args.dataset,
        train_transform = transform_train,
        valid_transform=transform_test,
        batch_size = args.batch_size
    )
    test_loader = load_test_set(
        dataset_name = args.dataset,
        transform = transform_test,
        batch_size = args.batch_size
    )
    
    
    # Test
    if args.regenerate_thre:
        epoch_acc, conf_acc, early_exit_acc, early_exit_rate, early_exit_acc_total = test(
            model = model,
            dataloader = valid_loader,
            threshold = threshold,
            device = args.device,
            enable_tqdm = not args.mute_tqdm
        )
        threshold = get_conf_threshold(conf_acc, acc_threshold=args.acc_thre, enable_tqdm=not args.mute_tqdm, early_exit_filter=args.early_exit_filter)
    
    epoch_acc, conf_acc, early_exit_acc, early_exit_rate, early_exit_acc_total = test(
        model = model,
        dataloader = test_loader,
        threshold = threshold,
        device = args.device,
        enable_tqdm = not args.mute_tqdm
    )
    print(epoch_acc, early_exit_acc_total)
    print(early_exit_rate)
    print(early_exit_acc)
    
    threshold = get_conf_threshold(conf_acc, acc_threshold=args.acc_thre, enable_tqdm=not args.mute_tqdm, early_exit_filter=args.early_exit_filter)
    
    epoch_acc, conf_acc, early_exit_acc, early_exit_rate, early_exit_acc_total = test(
        model = model,
        dataloader = test_loader,
        threshold = threshold,
        device = args.device,
        enable_tqdm = not args.mute_tqdm
    )
    print(epoch_acc, early_exit_acc_total)
    print(early_exit_rate)
    print(early_exit_acc)