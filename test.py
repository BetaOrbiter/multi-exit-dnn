import os
import json
import argparse
from tqdm import tqdm

import torch
import torch.nn.functional as F
from collections import OrderedDict

from src.datasets import load_train_valid_set, load_test_set, get_classnum
from src.utils.get_conf_threshold import get_conf_threshold
from src.utils.runtime_profiler import MultiExitRuntimeProfiler
from src.utils.flops_calculator import MultiExitTransferCalculator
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
                        choices=['CIFAR10', 'CIFAR100', 'ImageNet100'])
    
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
    
    # Output
    parser.add_argument('--output_json', type=str, default=None,
                        help='Path to save JSON output (default: ./results/{dataset}_{model}.json)')
    
    # Runtime profiling parameters
    parser.add_argument('--profile_warmup', default=20, type=int,
                        help='Number of warmup iterations for profiling')
    parser.add_argument('--profile_iterations', default=200, type=int,
                        help='Number of measurement iterations for profiling')
    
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


def calculate_runtime_for_model(model, model_name, dataset_name, args):
    """计算模型的运行时性能"""
    # 根据模型和数据集确定输入尺寸
    if 'Inception' in model_name:
        # Inception 系列必须使用 299x299
        input_size = (args.batch_size, 3, 299, 299)
    elif 'vit' in model_name.lower() or 'ViT' in model_name:
        # ViT 必须使用 224x224
        input_size = (args.batch_size, 3, 224, 224)
    elif dataset_name in ['CIFAR10', 'CIFAR100']:
        # CIFAR 数据集使用 32x32 (仅适用于支持小尺寸的模型)
        input_size = (args.batch_size, 3, 32, 32)
    elif dataset_name == 'ImageNet100':
        # ImageNet100 使用 224x224
        input_size = (args.batch_size, 3, 224, 224) 
    else:
        # 其他情况默认 224x224
        input_size = (args.batch_size, 3, 224, 224)
    
    profiler = MultiExitRuntimeProfiler(
        model, 
        input_size=input_size,
        num_warmup=args.profile_warmup,
        num_iterations=args.profile_iterations,
        device=args.device
    )
    stats = profiler.profile()
    return stats


def calculate_transfer_for_model(model, model_name, dataset_name, args):
    """计算模型的数据传输量"""
    # 根据模型和数据集确定输入尺寸
    if 'Inception' in model_name:
        # Inception 系列必须使用 299x299
        input_size = (1, 3, 299, 299)
    elif 'vit' in model_name.lower() or 'ViT' in model_name:
        # ViT 必须使用 224x224
        input_size = (1, 3, 224, 224)
    elif dataset_name in ['CIFAR10', 'CIFAR100']:
        # CIFAR 数据集使用 32x32 (仅适用于支持小尺寸的模型)
        input_size = (1, 3, 32, 32)
    else:
        # 其他情况默认 224x224
        input_size = (1, 3, 224, 224)
    
    calculator = MultiExitTransferCalculator(model, input_size=input_size)
    transfer_stats = calculator.calculate()
    return transfer_stats


def format_output_json(model_name,dataset_name, runtime_stats, transfer_stats, epoch_acc, early_exit_rate, early_exit_acc):
    """
    格式化输出为指定的 JSON 格式
    
    Args:
        model_name: 模型名称
        runtime_stats: 运行时统计结果 (NetworkRuntimeStats)
        transfer_stats: 数据传输统计结果 (List[ExitTransferStats])
        epoch_acc: 每个出口的准确率 (tensor)
        early_exit_rate: 每个出口的退出率 (list)
        early_exit_acc: 每个出口的准确率 (list, 基于早退出)
    """
    layers = []
    
    for idx, exit_stat in enumerate(runtime_stats.exit_stats):
        # 获取对应的传输数据量(只使用 TransferCalculator 的结果)
        transfer_size_bytes = 0
        transfer_shape = ()
        if idx < len(transfer_stats):
            transfer_size_bytes = transfer_stats[idx].transfer_data_size
            transfer_shape = transfer_stats[idx].transfer_data_shape
        
        layer_info = {
            "Id": idx,
            "IsExit": True,
            "FloatPointOperation": exit_stat.backbone_time_ms,  # 骨干网络运行时间(ms)
            "ExternalOperation": exit_stat.exit_head_time_ms,  # 出口头运行时间(ms)
            "TransferSizeBytes": transfer_size_bytes,  # 传输数据量(字节) - 单样本
            "TransferSizeKB": round(transfer_size_bytes / 1024, 2),  # 传输数据量(KB)
            "TransferShape": list(transfer_shape),  # 传输数据形状 (1, C, H, W)
            "DropoutRate": early_exit_rate[idx],
            "accuracy": early_exit_acc[idx]
        }
        
        layers.append(layer_info)
    
    # 最后一个出口
    if layers:
        layers[-1]["IsExit"] = False
        layers[-1]["DropoutRate"] = 1.0
    
    output = {
        "Layers": layers,
        "Name": model_name,
        "DataSet" : dataset_name,
        "BatchSize": runtime_stats.batch_size,
        "TotalRuntimeMs": runtime_stats.total_time_ms,
        "PerSampleMs": runtime_stats.total_time_ms / runtime_stats.batch_size
    }
    
    return output


if __name__ == '__main__':
    args = get_arguments()
    
    # 自动拼接 weight_dir
    weight_dir = f'./weights/{args.dataset}/{args.model}'
    
    # 确定输出路径
    if args.output_json is None:
        os.makedirs('./results', exist_ok=True)
        output_json_path = f'./results/{args.dataset}_{args.model}.json'
    else:
        output_json_path = args.output_json
        os.makedirs(os.path.dirname(output_json_path) or '.', exist_ok=True)
    
    # Load model
    model, transform_train, transform_test = load_model(
        model_name = args.model,
        num_classes = get_classnum(args.dataset)
    )
    
    # Load weight
    exits_weight_path = os.path.join(weight_dir, 'best_exits.pth')
    exits_weight = torch.load(exits_weight_path)

    # 兼容不同版本保存的 DenseNet 等 exit_heads 结构（线性层索引差异）
    # 如果权重使用索引 2 存放 Linear（无 Dropout），而模型结构是索引 3（带 Dropout），则重映射到 3
    if isinstance(exits_weight, dict):
        needs_remap = any(k.split('.')[:2][1] == '2' and k.split('.')[-1] in ('weight', 'bias') for k in exits_weight.keys())
        if needs_remap:
            remapped = OrderedDict()
            for k, v in exits_weight.items():
                parts = k.split('.')
                if len(parts) >= 3 and parts[1] == '2' and parts[-1] in ('weight', 'bias'):
                    parts[1] = '3'
                    new_k = '.'.join(parts)
                    remapped[new_k] = v
                else:
                    remapped[k] = v
            exits_weight = remapped
    model.exit_heads.load_state_dict(exits_weight)
    
    with open(os.path.join(weight_dir, 'threshold.jsonl'), 'r') as f:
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
    
    # Calculate Runtime
    print("\nProfiling runtime performance...")
    print(f"Using batch_size={args.batch_size}, "
          f"warmup={args.profile_warmup}, iterations={args.profile_iterations}")
    
    runtime_stats = calculate_runtime_for_model(model, args.model, args.dataset, args)
    
    # Calculate Transfer Data Size
    print("\nCalculating data transfer size...")
    transfer_stats = calculate_transfer_for_model(model, args.model, args.dataset, args)
    
    # 打印运行时统计
    profiler = MultiExitRuntimeProfiler(model, device=args.device)
    profiler.print_stats(runtime_stats)
    
    # 打印传输数据量统计
    print("\nData Transfer Statistics:")
    print("-" * 70)
    print(f"{'Exit':<10} {'Transfer Size':>20} {'Shape':>35}")
    print("-" * 70)
    for ts in transfer_stats:
        size_kb = ts.transfer_data_size / 1024
        shape_str = str(ts.transfer_data_shape)
        print(f"{ts.exit_idx:<10} {size_kb:>18.2f} KB {shape_str:>35}")
    print("-" * 70)
    
    # Format output
    output_data = format_output_json(
        model_name=args.model,
        dataset_name=args.dataset,
        runtime_stats=runtime_stats,
        transfer_stats=transfer_stats,
        epoch_acc=epoch_acc,
        early_exit_rate=early_exit_rate,
        early_exit_acc=early_exit_acc
    )
    
    # Save to JSON
    with open(output_json_path, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\nResults saved to: {output_json_path}")
    
    # Print summary
    print("\n" + "="*60)
    print("Test Results Summary:")
    print("="*60)
    print(f"Model: {args.model}")
    print(f"Dataset: {args.dataset}")
    print(f"Number of exits: {model.exits_num}")
    print(f"Per-exit accuracy: {epoch_acc.tolist()}")
    print(f"Early exit total accuracy: {early_exit_acc_total:.4f}")
    print(f"Early exit rate per exit: {early_exit_rate}")
    print(f"Total runtime: {runtime_stats.total_time_ms:.2f} ms (batch={runtime_stats.batch_size})")
    print(f"Per-sample time: {runtime_stats.total_time_ms / runtime_stats.batch_size:.3f} ms")
    print("="*60)