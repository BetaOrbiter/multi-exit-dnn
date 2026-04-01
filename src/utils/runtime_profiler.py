"""
Multi-Exit Network Runtime Profiler

基于实际运行时间统计每个出口的计算开销
"""

import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Dict, Any
from dataclasses import dataclass
import numpy as np


@dataclass
class ExitRuntimeStats:
    """单个出口的运行时统计信息"""
    exit_idx: int
    backbone_time_ms: float      # 从上一个出口到当前出口的骨干网络平均耗时(ms)
    exit_head_time_ms: float     # 出口头平均耗时(ms)
    cumulative_time_ms: float    # 累积总耗时(ms)
    std_time_ms: float           # 标准差(ms)
    transfer_data_size: int      # 传输数据量(字节) - 注意:这是批次级别的,仅供参考
    transfer_data_shape: Tuple   # 传输数据形状 - 包含batch维度


@dataclass
class NetworkRuntimeStats:
    """整个网络的运行时统计信息"""
    total_time_ms: float
    total_params: int
    exit_stats: List[ExitRuntimeStats]
    batch_size: int
    num_warmup: int
    num_iterations: int


class MultiExitRuntimeProfiler:
    """多出口网络运行时性能分析器"""
    
    def __init__(
        self, 
        model: nn.Module, 
        input_size: Tuple[int, ...] = (32, 3, 224, 224),
        num_warmup: int = 20,  # 增加预热次数
        num_iterations: int = 200,  # 增加测量次数
        device: str = 'cuda'
    ):
        """
        Args:
            model: 多出口网络模型
            input_size: 输入尺寸 (batch, channels, height, width)
            num_warmup: 预热次数
            num_iterations: 实际测量次数
            device: 运行设备
        """
        self.model = model.to(device)
        self.model.eval()
        self.input_size = input_size
        self.num_warmup = num_warmup
        self.num_iterations = num_iterations
        self.device = device
        
    def _get_data_size_bytes(self, tensor: torch.Tensor) -> int:
        """计算张量的字节大小"""
        return tensor.numel() * tensor.element_size()
    
    def _measure_time(self, func, *args, **kwargs) -> float:
        """测量函数运行时间(ms) - 改进版"""
        if self.device == 'cuda':
            # 关键改进：使用 CUDA Event 精确测量
            torch.cuda.synchronize()  # 确保之前的操作完成
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            
            start.record()
            with torch.no_grad():
                result = func(*args, **kwargs)
            end.record()
            
            torch.cuda.synchronize()  # 等待操作完成
            elapsed_time = start.elapsed_time(end)  # ms
            return elapsed_time, result
        else:
            # CPU 使用 perf_counter
            start = time.perf_counter()
            with torch.no_grad():
                result = func(*args, **kwargs)
            end = time.perf_counter()
            return (end - start) * 1000, result  # 转换为ms
    
    def profile_resnet(self) -> NetworkRuntimeStats:
        """改进的 ResNet 性能分析"""
        model = self.model
        exit_stats = []
        
        # 关键改进：确保模型在正确的设备上
        model = model.to(self.device)
        model.eval()
        
        # 更充分的预热
        x_warmup = torch.randn(*self.input_size).to(self.device)
        for _ in range(self.num_warmup):
            with torch.no_grad():
                if self.device == 'cuda':
                    torch.cuda.synchronize()
                _ = model.forward_train(x_warmup)
                if self.device == 'cuda':
                    torch.cuda.synchronize()
        
        # 清理缓存
        if self.device == 'cuda':
            torch.cuda.empty_cache()
        
        # 准备数据
        x = torch.randn(*self.input_size).to(self.device)
        
        # 测量 stem
        stem_times = []
        for _ in range(self.num_iterations):
            x_temp = x.clone()
            elapsed, x_stem = self._measure_time(lambda: self._run_stem(x_temp))
            stem_times.append(elapsed)
        
        stem_time_avg = np.mean(stem_times)
        stem_time_std = np.std(stem_times)
        
        # 第一个出口
        exit_head_times = []
        for _ in range(self.num_iterations):
            x_temp = x_stem.clone()
            elapsed, _ = self._measure_time(
                lambda: model.exit_heads[0](
                    torch.flatten(model.avgpool(x_temp), 1)
                )
            )
            exit_head_times.append(elapsed)
        
        exit_head_time_avg = np.mean(exit_head_times)
        
        cumulative_time = stem_time_avg
        exit_stats.append(ExitRuntimeStats(
            exit_idx=0,
            backbone_time_ms=stem_time_avg,
            exit_head_time_ms=exit_head_time_avg,
            cumulative_time_ms=cumulative_time,
            std_time_ms=stem_time_std,
            transfer_data_size=self._get_data_size_bytes(x_stem),
            transfer_data_shape=tuple(x_stem.shape)
        ))
        
        # 测量每个 block
        x_current = x_stem
        for idx, block in enumerate(model.blocks):
            block_times = []
            for _ in range(self.num_iterations):
                x_temp = x_current.clone()
                elapsed, x_out = self._measure_time(lambda: block(x_temp))
                block_times.append(elapsed)
            
            block_time_avg = np.mean(block_times)
            block_time_std = np.std(block_times)
            
            # 更新 x_current 用于下一个 block
            with torch.no_grad():
                x_current = block(x_current)
            
            # 测量出口头
            exit_head_times = []
            for _ in range(self.num_iterations):
                x_temp = x_current.clone()
                elapsed, _ = self._measure_time(
                    lambda: model.exit_heads[idx + 1](
                        torch.flatten(model.avgpool(x_temp), 1)
                    )
                )
                exit_head_times.append(elapsed)
            
            exit_head_time_avg = np.mean(exit_head_times)
            cumulative_time += block_time_avg
            
            exit_stats.append(ExitRuntimeStats(
                exit_idx=idx + 1,
                backbone_time_ms=block_time_avg,
                exit_head_time_ms=exit_head_time_avg,
                cumulative_time_ms=cumulative_time,
                std_time_ms=block_time_std,
                transfer_data_size=self._get_data_size_bytes(x_current),
                transfer_data_shape=tuple(x_current.shape)
            ))
        
        total_params = sum(p.numel() for p in model.parameters())
        return NetworkRuntimeStats(
            total_time_ms=cumulative_time,
            total_params=total_params,
            exit_stats=exit_stats,
            batch_size=self.input_size[0],
            num_warmup=self.num_warmup,
            num_iterations=self.num_iterations
        )
    
    def _run_stem(self, x):
        """运行 ResNet stem"""
        model = self.model
        x = model.resnet.conv1(x)
        x = model.resnet.bn1(x)
        x = model.resnet.relu(x)
        x = model.resnet.maxpool(x)
        return x
    
    def profile_vit(self) -> NetworkRuntimeStats:
        """分析 ViT 类网络"""
        model = self.model
        exit_stats = []
        
        # 预热
        x_warmup = torch.randn(*self.input_size).to(self.device)
        for _ in range(self.num_warmup):
            with torch.no_grad():
                _ = model.forward_train(x_warmup)
        
        x = torch.randn(*self.input_size).to(self.device)
        
        # Patch embedding
        embed_times = []
        for _ in range(self.num_iterations):
            x_temp = x.clone()
            elapsed, x_embed = self._measure_time(lambda: self._run_vit_embed(x_temp))
            embed_times.append(elapsed)
        
        cumulative_time = np.mean(embed_times)
        
        # 每个 transformer block 有两个出口
        with torch.no_grad():
            x_current = self._run_vit_embed(x)
        
        for idx, block in enumerate(model.vit.blocks):
            # Attention 部分
            attn_times = []
            for _ in range(self.num_iterations):
                x_temp = x_current.clone()
                elapsed, x_attn = self._measure_time(
                    lambda: x_temp + block.drop_path1(block.ls1(block.attn(block.norm1(x_temp))))
                )
                attn_times.append(elapsed)
            
            attn_time_avg = np.mean(attn_times)
            cumulative_time += attn_time_avg
            
            with torch.no_grad():
                x_after_attn = x_current + block.drop_path1(block.ls1(block.attn(block.norm1(x_current))))
            
            # 测量出口头
            exit_head_times = []
            for _ in range(self.num_iterations):
                x_temp = x_after_attn.clone()
                elapsed, _ = self._measure_time(lambda: model.exit(x_temp, idx * 2))
                exit_head_times.append(elapsed)
            
            exit_stats.append(ExitRuntimeStats(
                exit_idx=idx * 2,
                backbone_time_ms=attn_time_avg,
                exit_head_time_ms=np.mean(exit_head_times),
                cumulative_time_ms=cumulative_time,
                std_time_ms=np.std(attn_times),
                transfer_data_size=self._get_data_size_bytes(x_after_attn),
                transfer_data_shape=tuple(x_after_attn.shape)
            ))
            
            # MLP 部分
            mlp_times = []
            for _ in range(self.num_iterations):
                x_temp = x_after_attn.clone()
                elapsed, x_mlp = self._measure_time(
                    lambda: x_temp + block.drop_path2(block.ls2(block.mlp(block.norm2(x_temp))))
                )
                mlp_times.append(elapsed)
            
            mlp_time_avg = np.mean(mlp_times)
            cumulative_time += mlp_time_avg
            
            with torch.no_grad():
                x_current = x_after_attn + block.drop_path2(block.ls2(block.mlp(block.norm2(x_after_attn))))
            
            exit_stats.append(ExitRuntimeStats(
                exit_idx=idx * 2 + 1,
                backbone_time_ms=mlp_time_avg,
                exit_head_time_ms=np.mean(exit_head_times),
                cumulative_time_ms=cumulative_time,
                std_time_ms=np.std(mlp_times),
                transfer_data_size=self._get_data_size_bytes(x_current),
                transfer_data_shape=tuple(x_current.shape)
            ))
        
        total_params = sum(p.numel() for p in model.parameters())
        return NetworkRuntimeStats(
            total_time_ms=cumulative_time,
            total_params=total_params,
            exit_stats=exit_stats,
            batch_size=self.input_size[0],
            num_warmup=self.num_warmup,
            num_iterations=self.num_iterations
        )
    
    def _run_vit_embed(self, x):
        """运行 ViT patch embedding"""
        model = self.model
        x = model.vit.patch_embed(x)
        x = model.vit._pos_embed(x)
        x = model.vit.norm_pre(x)
        return x
    
    def profile_generic(self) -> NetworkRuntimeStats:
        """通用分析方法"""
        model = self.model
        exit_stats = []
        
        # 预热
        x_warmup = torch.randn(*self.input_size).to(self.device)
        for _ in range(self.num_warmup):
            with torch.no_grad():
                _ = model.forward_train(x_warmup)
        
        # 使用 forward 方法记录每层时间
        layer_runtimes_list = []
        for _ in range(self.num_iterations):
            x = torch.randn(*self.input_size).to(self.device)
            layer_runtimes = []
            with torch.no_grad():
                _ = model.forward(x, layer_runtimes)
            layer_runtimes_list.append(layer_runtimes)
        
        # 计算平均时间
        layer_runtimes_array = np.array(layer_runtimes_list)
        avg_times = np.diff(layer_runtimes_array, axis=1).mean(axis=0) * 1000  # 转换为ms
        
        cumulative_time = 0
        for idx in range(model.exits_num):
            if idx < len(avg_times):
                backbone_time = avg_times[idx]
            else:
                backbone_time = 0
            
            cumulative_time += backbone_time
            
            # 获取中间特征用于计算传输大小
            with torch.no_grad():
                x_dummy = torch.randn(*self.input_size).to(self.device)
                outputs = model.forward_train(x_dummy)
            
            exit_stats.append(ExitRuntimeStats(
                exit_idx=idx,
                backbone_time_ms=backbone_time,
                exit_head_time_ms=0.0,  # 简化处理
                cumulative_time_ms=cumulative_time,
                std_time_ms=0.0,
                transfer_data_size=0,
                transfer_data_shape=(0,)
            ))
        
        total_params = sum(p.numel() for p in model.parameters())
        return NetworkRuntimeStats(
            total_time_ms=cumulative_time,
            total_params=total_params,
            exit_stats=exit_stats,
            batch_size=self.input_size[0],
            num_warmup=self.num_warmup,
            num_iterations=self.num_iterations
        )
    
    def profile_squeezenet(self) -> NetworkRuntimeStats:
        """SqueezeNet 性能分析"""
        model = self.model
        exit_stats = []
        
        # 预热
        x_warmup = torch.randn(*self.input_size).to(self.device)
        for _ in range(self.num_warmup):
            with torch.no_grad():
                if self.device == 'cuda':
                    torch.cuda.synchronize()
                _ = model.forward_train(x_warmup)
                if self.device == 'cuda':
                    torch.cuda.synchronize()
        
        if self.device == 'cuda':
            torch.cuda.empty_cache()
        
        x = torch.randn(*self.input_size).to(self.device)
        cumulative_time = 0
        x_current = x
        exit_map_idx = 0  # 出口映射索引
        
        # 逐层测量
        for idx, layer in enumerate(model.squeezenet.features):
            layer_times = []
            
            for _ in range(self.num_iterations):
                x_temp = x_current.clone()
                elapsed, x_out = self._measure_time(lambda: layer(x_temp))
                layer_times.append(elapsed)
            
            layer_time_avg = np.mean(layer_times)
            layer_time_std = np.std(layer_times)
            cumulative_time += layer_time_avg
            
            # 更新 x_current
            with torch.no_grad():
                x_current = layer(x_current)
            
            # 如果这一层后有出口
            if idx in model.eid_dict:
                # 测量出口头
                exit_head_times = []
                for _ in range(self.num_iterations):
                    x_temp = x_current.clone()
                    elapsed, _ = self._measure_time(
                        lambda: model.exit_heads[exit_map_idx](x_temp)
                    )
                    exit_head_times.append(elapsed)
                
                exit_head_time_avg = np.mean(exit_head_times)
                
                # backbone_time 是从上一个出口到当前出口的时间
                if exit_map_idx > 0:
                    backbone_time = cumulative_time - exit_stats[exit_map_idx - 1].cumulative_time_ms
                else:
                    backbone_time = cumulative_time
                
                exit_stats.append(ExitRuntimeStats(
                    exit_idx=exit_map_idx,
                    backbone_time_ms=backbone_time,
                    exit_head_time_ms=exit_head_time_avg,
                    cumulative_time_ms=cumulative_time,
                    std_time_ms=layer_time_std,
                    transfer_data_size=self._get_data_size_bytes(x_current),
                    transfer_data_shape=tuple(x_current.shape)
                ))
                exit_map_idx += 1
        
        total_params = sum(p.numel() for p in model.parameters())
        return NetworkRuntimeStats(
            total_time_ms=cumulative_time,
            total_params=total_params,
            exit_stats=exit_stats,
            batch_size=self.input_size[0],
            num_warmup=self.num_warmup,
            num_iterations=self.num_iterations
        )
    
    def profile_mobilenet(self) -> NetworkRuntimeStats:
        """MobileNet 性能分析"""
        model = self.model
        exit_stats = []
        
        # 预热
        x_warmup = torch.randn(*self.input_size).to(self.device)
        for _ in range(self.num_warmup):
            with torch.no_grad():
                if self.device == 'cuda':
                    torch.cuda.synchronize()
                _ = model.forward_train(x_warmup)
                if self.device == 'cuda':
                    torch.cuda.synchronize()
        
        if self.device == 'cuda':
            torch.cuda.empty_cache()
        
        x = torch.randn(*self.input_size).to(self.device)
        cumulative_time = 0
        x_current = x
        prev_exit_idx = -1
        
        # 逐层测量
        for idx, layer in enumerate(model.mobilenet.features):
            layer_times = []
            
            for _ in range(self.num_iterations):
                x_temp = x_current.clone()
                elapsed, x_out = self._measure_time(lambda: layer(x_temp))
                layer_times.append(elapsed)
            
            layer_time_avg = np.mean(layer_times)
            layer_time_std = np.std(layer_times)
            cumulative_time += layer_time_avg
            
            # 更新 x_current
            with torch.no_grad():
                x_current = layer(x_current)
            
            # 如果这一层后有出口
            if idx in model.exit_indices:
                exit_idx = model.exit_indices.index(idx)
                
                # 测量出口头
                exit_head_times = []
                for _ in range(self.num_iterations):
                    x_temp = x_current.clone()
                    elapsed, _ = self._measure_time(
                        lambda: model.exit_heads[exit_idx](x_temp)
                    )
                    exit_head_times.append(elapsed)
                
                exit_head_time_avg = np.mean(exit_head_times)
                
                # backbone_time 是从上一个出口到当前出口的时间
                if prev_exit_idx >= 0:
                    backbone_time = cumulative_time - exit_stats[prev_exit_idx].cumulative_time_ms
                else:
                    backbone_time = cumulative_time
                
                exit_stats.append(ExitRuntimeStats(
                    exit_idx=exit_idx,
                    backbone_time_ms=backbone_time,
                    exit_head_time_ms=exit_head_time_avg,
                    cumulative_time_ms=cumulative_time,
                    std_time_ms=layer_time_std,
                    transfer_data_size=self._get_data_size_bytes(x_current),
                    transfer_data_shape=tuple(x_current.shape)
                ))
                prev_exit_idx = exit_idx
        
        total_params = sum(p.numel() for p in model.parameters())
        return NetworkRuntimeStats(
            total_time_ms=cumulative_time,
            total_params=total_params,
            exit_stats=exit_stats,
            batch_size=self.input_size[0],
            num_warmup=self.num_warmup,
            num_iterations=self.num_iterations
        )
    
    def profile_densenet(self) -> NetworkRuntimeStats:
        """DenseNet 性能分析"""
        model = self.model
        exit_stats = []
        
        # 预热
        x_warmup = torch.randn(*self.input_size).to(self.device)
        for _ in range(self.num_warmup):
            with torch.no_grad():
                if self.device == 'cuda':
                    torch.cuda.synchronize()
                _ = model.forward_train(x_warmup)
                if self.device == 'cuda':
                    torch.cuda.synchronize()
        
        if self.device == 'cuda':
            torch.cuda.empty_cache()
        
        x = torch.randn(*self.input_size).to(self.device)
        cumulative_time = 0
        x_current = x
        prev_exit_idx = -1
        
        # 逐层测量
        for idx, layer in enumerate(model.densenet.features):
            layer_times = []
            
            for _ in range(self.num_iterations):
                x_temp = x_current.clone()
                elapsed, x_out = self._measure_time(lambda: layer(x_temp))
                layer_times.append(elapsed)
            
            layer_time_avg = np.mean(layer_times)
            layer_time_std = np.std(layer_times)
            cumulative_time += layer_time_avg
            
            # 更新 x_current
            with torch.no_grad():
                x_current = layer(x_current)
            
            # 如果这一层后有出口
            if idx in model.exit_positions:
                exit_idx = model.exit_positions.index(idx)
                
                # 测量出口头
                exit_head_times = []
                for _ in range(self.num_iterations):
                    x_temp = x_current.clone()
                    elapsed, _ = self._measure_time(
                        lambda: model.exit_heads[exit_idx](x_temp)
                    )
                    exit_head_times.append(elapsed)
                
                exit_head_time_avg = np.mean(exit_head_times)
                
                # backbone_time 是从上一个出口到当前出口的时间
                if prev_exit_idx >= 0:
                    backbone_time = cumulative_time - exit_stats[prev_exit_idx].cumulative_time_ms
                else:
                    backbone_time = cumulative_time
                
                exit_stats.append(ExitRuntimeStats(
                    exit_idx=exit_idx,
                    backbone_time_ms=backbone_time,
                    exit_head_time_ms=exit_head_time_avg,
                    cumulative_time_ms=cumulative_time,
                    std_time_ms=layer_time_std,
                    transfer_data_size=self._get_data_size_bytes(x_current),
                    transfer_data_shape=tuple(x_current.shape)
                ))
                prev_exit_idx = exit_idx
        
        total_params = sum(p.numel() for p in model.parameters())
        return NetworkRuntimeStats(
            total_time_ms=cumulative_time,
            total_params=total_params,
            exit_stats=exit_stats,
            batch_size=self.input_size[0],
            num_warmup=self.num_warmup,
            num_iterations=self.num_iterations
        )
    
    def profile_inception(self) -> NetworkRuntimeStats:
        """Inception 系列性能分析 (InceptionV3/V4/ResNetV2)"""
        model = self.model
        exit_stats = []
        cumulative_time = 0  # 保底初始化，避免未赋值
        
        # 预热
        x_warmup = torch.randn(*self.input_size).to(self.device)
        for _ in range(self.num_warmup):
            with torch.no_grad():
                if self.device == 'cuda':
                    torch.cuda.synchronize()
                _ = model.forward_train(x_warmup)
                if self.device == 'cuda':
                    torch.cuda.synchronize()
        
        if self.device == 'cuda':
            torch.cuda.empty_cache()
        
        x = torch.randn(*self.input_size).to(self.device)
        
        # InceptionV3 特殊处理
        if hasattr(model.inception, 'Conv2d_1a_3x3'):
            cumulative_time = 0
            
            # Stem
            stem_modules = ['Conv2d_1a_3x3', 'Conv2d_2a_3x3', 'Conv2d_2b_3x3', 
                           'Conv2d_3b_1x1', 'Conv2d_4a_3x3']
            stem_times = []
            for _ in range(self.num_iterations):
                x_temp = x.clone()
                elapsed, x_stem = self._measure_time(lambda: self._run_inception_stem(x_temp))
                stem_times.append(elapsed)
            
            stem_time_avg = np.mean(stem_times)
            cumulative_time += stem_time_avg
            
            with torch.no_grad():
                x_current = self._run_inception_stem(x)
            
            # 第一个出口
            exit_head_times = []
            for _ in range(self.num_iterations):
                x_temp = x_current.clone()
                elapsed, _ = self._measure_time(lambda: model.exit_heads[0](x_temp))
                exit_head_times.append(elapsed)
            
            exit_stats.append(ExitRuntimeStats(
                exit_idx=0,
                backbone_time_ms=stem_time_avg,
                exit_head_time_ms=np.mean(exit_head_times),
                cumulative_time_ms=cumulative_time,
                std_time_ms=np.std(stem_times),
                transfer_data_size=self._get_data_size_bytes(x_current),
                transfer_data_shape=tuple(x_current.shape)
            ))
            
            # Mixed blocks
            mixed_blocks = ['Mixed_5b', 'Mixed_5c', 'Mixed_5d',
                           'Mixed_6a', 'Mixed_6b', 'Mixed_6c', 'Mixed_6d', 'Mixed_6e',
                           'Mixed_7a', 'Mixed_7b', 'Mixed_7c']
            
            for exit_idx, block_name in enumerate(mixed_blocks, start=1):
                if hasattr(model.inception, block_name):
                    block = getattr(model.inception, block_name)
                    
                    block_times = []
                    for _ in range(self.num_iterations):
                        x_temp = x_current.clone()
                        elapsed, x_out = self._measure_time(lambda: block(x_temp))
                        block_times.append(elapsed)
                    
                    block_time_avg = np.mean(block_times)
                    cumulative_time += block_time_avg
                    
                    with torch.no_grad():
                        x_current = block(x_current)
                    
                    # 测量出口头
                    exit_head_times = []
                    for _ in range(self.num_iterations):
                        x_temp = x_current.clone()
                        elapsed, _ = self._measure_time(lambda: model.exit_heads[exit_idx](x_temp))
                        exit_head_times.append(elapsed)
                    
                    exit_stats.append(ExitRuntimeStats(
                        exit_idx=exit_idx,
                        backbone_time_ms=block_time_avg,
                        exit_head_time_ms=np.mean(exit_head_times),
                        cumulative_time_ms=cumulative_time,
                        std_time_ms=np.std(block_times),
                        transfer_data_size=self._get_data_size_bytes(x_current),
                        transfer_data_shape=tuple(x_current.shape)
                    ))
        
        # InceptionV4 (有 features 属性)
        elif hasattr(model.inception, 'features') and hasattr(model, 'exits_num') and not hasattr(model, 'exit_indices'):
            # InceptionV4 逻辑
            cumulative_time = 0
            x_current = x
            exit_idx = 0
            
            # InceptionV4 出口位置
            exit_positions = list(range(3, 7)) + [7] + list(range(8, 15)) + [15] + list(range(16, 19))
            
            for idx, layer in enumerate(model.inception.features):
                layer_times = []
                
                for _ in range(self.num_iterations):
                    x_temp = x_current.clone()
                    elapsed, x_out = self._measure_time(lambda: layer(x_temp))
                    layer_times.append(elapsed)
                
                layer_time_avg = np.mean(layer_times)
                cumulative_time += layer_time_avg
                
                with torch.no_grad():
                    x_current = layer(x_current)
                
                if idx in exit_positions:
                    # 测量出口头
                    exit_head_times = []
                    for _ in range(self.num_iterations):
                        x_temp = x_current.clone()
                        elapsed, _ = self._measure_time(lambda: model.exit_heads[exit_idx](x_temp))
                        exit_head_times.append(elapsed)
                    
                    # backbone_time 是从上一个出口到当前出口
                    if exit_idx > 0:
                        backbone_time = cumulative_time - exit_stats[exit_idx-1].cumulative_time_ms
                    else:
                        backbone_time = cumulative_time
                    
                    exit_stats.append(ExitRuntimeStats(
                        exit_idx=exit_idx,
                        backbone_time_ms=backbone_time,
                        exit_head_time_ms=np.mean(exit_head_times),
                        cumulative_time_ms=cumulative_time,
                        std_time_ms=np.std(layer_times),
                        transfer_data_size=self._get_data_size_bytes(x_current),
                        transfer_data_shape=tuple(x_current.shape)
                    ))
                    exit_idx += 1
        
        # InceptionResNetV2 (动态出口位置)
        elif hasattr(model, 'exit_indices'):
            # InceptionResNetV2：兼容 timm 可能没有 features 的情况
            x_current = x
            exit_idx = 0
            features = getattr(model.inception, 'features', None)

            def iterate_layers():
                if features is not None:
                    for idx, layer in enumerate(features):
                        yield idx, layer
                else:
                    for idx, layer in enumerate(model.inception.children()):
                        yield idx, layer

            for idx, layer in iterate_layers():
                layer_times = []
                for _ in range(self.num_iterations):
                    x_temp = x_current.clone()
                    elapsed, x_out = self._measure_time(lambda: layer(x_temp))
                    layer_times.append(elapsed)
                layer_time_avg = np.mean(layer_times)
                cumulative_time += layer_time_avg

                with torch.no_grad():
                    x_current = layer(x_current)

                if idx in model.exit_indices:
                    exit_head_times = []
                    for _ in range(self.num_iterations):
                        x_temp = x_current.clone()
                        elapsed, _ = self._measure_time(lambda: model.exit_heads[exit_idx](x_temp))
                        exit_head_times.append(elapsed)

                    if exit_idx > 0:
                        backbone_time = cumulative_time - exit_stats[exit_idx - 1].cumulative_time_ms
                    else:
                        backbone_time = cumulative_time

                    exit_stats.append(ExitRuntimeStats(
                        exit_idx=exit_idx,
                        backbone_time_ms=backbone_time,
                        exit_head_time_ms=np.mean(exit_head_times),
                        cumulative_time_ms=cumulative_time,
                        std_time_ms=np.std(layer_times),
                        transfer_data_size=self._get_data_size_bytes(x_current),
                        transfer_data_shape=tuple(x_current.shape)
                    ))
                    exit_idx += 1
        
        total_params = sum(p.numel() for p in model.parameters())
        return NetworkRuntimeStats(
            total_time_ms=cumulative_time,
            total_params=total_params,
            exit_stats=exit_stats,
            batch_size=self.input_size[0],
            num_warmup=self.num_warmup,
            num_iterations=self.num_iterations
        )
    
    def _run_inception_stem(self, x):
        """运行 InceptionV3 stem"""
        model = self.model
        x = model.inception.Conv2d_1a_3x3(x)
        x = model.inception.Conv2d_2a_3x3(x)
        x = model.inception.Conv2d_2b_3x3(x)
        x = F.max_pool2d(x, kernel_size=3, stride=2)
        x = model.inception.Conv2d_3b_1x1(x)
        x = model.inception.Conv2d_4a_3x3(x)
        x = F.max_pool2d(x, kernel_size=3, stride=2)
        return x
    
    def profile(self) -> NetworkRuntimeStats:
        """自动检测模型类型并分析"""
        model_class = self.model.__class__.__name__
        
        # 先匹配 Inception，避免 InceptionResNetV2 误匹配到 ResNet
        if 'Inception' in model_class:
            return self.profile_inception()
        elif 'Resnet' in model_class or 'ResNet' in model_class:
            return self.profile_resnet()
        elif 'ViT' in model_class:
            return self.profile_vit()
        elif 'SqueezeNet' in model_class:
            return self.profile_squeezenet()
        elif 'MobileNet' in model_class:
            return self.profile_mobilenet()
        elif 'DenseNet' in model_class:
            return self.profile_densenet()
        else:
            raise ValueError(f"Unsupported model type: {model_class}")
    
    def print_stats(self, stats: NetworkRuntimeStats):
        """打印统计信息"""
        print("=" * 90)
        print(f"{'Multi-Exit Network Runtime Statistics':^90}")
        print("=" * 90)
        print(f"Total Runtime: {stats.total_time_ms:.2f} ms (batch_size={stats.batch_size})")
        print(f"Per-sample Time: {stats.total_time_ms / stats.batch_size:.2f} ms")
        print(f"Throughput: {1000 * stats.batch_size / stats.total_time_ms:.2f} samples/sec")
        print(f"Total Parameters: {stats.total_params:,} ({stats.total_params / 1e6:.2f} M)")
        print(f"Warmup iterations: {stats.num_warmup}, Measurement iterations: {stats.num_iterations}")
        print("-" * 90)
        print(f"{'Exit':<6} {'Backbone(ms)':>15} {'ExitHead(ms)':>15} {'Cumulative(ms)':>18} {'Std(ms)':>12}")
        print("-" * 90)
        
        for es in stats.exit_stats:
            print(f"{es.exit_idx:<6} {es.backbone_time_ms:>15.3f} {es.exit_head_time_ms:>15.3f} "
                  f"{es.cumulative_time_ms:>18.3f} {es.std_time_ms:>12.3f}")
        
        print("=" * 90)
    
    def to_dict(self, stats: NetworkRuntimeStats) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            'total_time_ms': stats.total_time_ms,
            'total_params': stats.total_params,
            'batch_size': stats.batch_size,
            'num_warmup': stats.num_warmup,
            'num_iterations': stats.num_iterations,
            'exits': [
                {
                    'exit_idx': es.exit_idx,
                    'backbone_time_ms': es.backbone_time_ms,
                    'exit_head_time_ms': es.exit_head_time_ms,
                    'cumulative_time_ms': es.cumulative_time_ms,
                    'std_time_ms': es.std_time_ms,
                    'transfer_data_size': es.transfer_data_size,
                    'transfer_data_shape': list(es.transfer_data_shape),
                }
                for es in stats.exit_stats
            ]
        }
