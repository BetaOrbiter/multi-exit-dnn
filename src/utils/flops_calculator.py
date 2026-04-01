"""
Multi-Exit Network Data Transfer Calculator

仅计算每个出口处切分时需要传输的中间数据量
"""

import torch
import torch.nn as nn
from typing import List, Tuple
from dataclasses import dataclass


@dataclass
class ExitTransferStats:
    """单个出口的数据传输统计"""
    exit_idx: int
    transfer_data_size: int      # 传输数据量(字节)
    transfer_data_shape: Tuple   # 传输数据形状


class MultiExitTransferCalculator:
    """多出口网络数据传输量计算器"""
    
    def __init__(self, model: nn.Module, input_size: Tuple[int, ...] = (1, 3, 224, 224)):
        """
        Args:
            model: 多出口网络模型
            input_size: 输入尺寸 (batch, channels, height, width)
        """
        self.model = model
        self.input_size = input_size
        self.device = next(model.parameters()).device
        
    def _get_data_size_bytes(self, tensor: torch.Tensor, dtype: torch.dtype = torch.float32) -> int:
        """计算张量的字节大小"""
        dtype_size = {
            torch.float32: 4,
            torch.float16: 2,
            torch.float64: 8,
            torch.int32: 4,
            torch.int64: 8,
        }
        return tensor.numel() * dtype_size.get(dtype, 4)
    
    def calculate_resnet(self) -> List[ExitTransferStats]:
        """ResNet 系列"""
        model = self.model
        stats = []
        
        with torch.no_grad():
            x = torch.zeros(*self.input_size).to(self.device)
            
            # Stem
            x = model.resnet.conv1(x)
            x = model.resnet.bn1(x)
            x = model.resnet.relu(x)
            x = model.resnet.maxpool(x)
            
            stats.append(ExitTransferStats(
                exit_idx=0,
                transfer_data_size=self._get_data_size_bytes(x),
                transfer_data_shape=tuple(x.shape)
            ))
            
            # Blocks
            for idx, block in enumerate(model.blocks):
                x = block(x)
                stats.append(ExitTransferStats(
                    exit_idx=idx + 1,
                    transfer_data_size=self._get_data_size_bytes(x),
                    transfer_data_shape=tuple(x.shape)
                ))
        
        return stats
    
    def calculate_vit(self) -> List[ExitTransferStats]:
        """ViT 系列"""
        model = self.model
        stats = []
        
        with torch.no_grad():
            x = torch.zeros(*self.input_size).to(self.device)
            
            # Patch embedding
            x = model.vit.patch_embed(x)
            x = model.vit._pos_embed(x)
            x = model.vit.norm_pre(x)
            
            # Transformer blocks
            for idx, block in enumerate(model.vit.blocks):
                # Attention
                x_after_attn = x + block.drop_path1(block.ls1(block.attn(block.norm1(x))))
                stats.append(ExitTransferStats(
                    exit_idx=idx * 2,
                    transfer_data_size=self._get_data_size_bytes(x_after_attn),
                    transfer_data_shape=tuple(x_after_attn.shape)
                ))
                
                # MLP
                x = x_after_attn + block.drop_path2(block.ls2(block.mlp(block.norm2(x_after_attn))))
                stats.append(ExitTransferStats(
                    exit_idx=idx * 2 + 1,
                    transfer_data_size=self._get_data_size_bytes(x),
                    transfer_data_shape=tuple(x.shape)
                ))
        
        return stats
    
    def calculate_squeezenet(self) -> List[ExitTransferStats]:
        """SqueezeNet"""
        model = self.model
        stats = []
        
        with torch.no_grad():
            x = torch.zeros(*self.input_size).to(self.device)
            exit_idx = 0
            
            for idx, layer in enumerate(model.squeezenet.features):
                x = layer(x)
                if idx in model.eid_dict:
                    stats.append(ExitTransferStats(
                        exit_idx=exit_idx,
                        transfer_data_size=self._get_data_size_bytes(x),
                        transfer_data_shape=tuple(x.shape)
                    ))
                    exit_idx += 1
        
        return stats
    
    def calculate_mobilenet(self) -> List[ExitTransferStats]:
        """MobileNet"""
        model = self.model
        stats = []
        
        with torch.no_grad():
            x = torch.zeros(*self.input_size).to(self.device)
            exit_idx = 0
            
            for idx, layer in enumerate(model.mobilenet.features):
                x = layer(x)
                if idx in model.exit_indices:
                    stats.append(ExitTransferStats(
                        exit_idx=exit_idx,
                        transfer_data_size=self._get_data_size_bytes(x),
                        transfer_data_shape=tuple(x.shape)
                    ))
                    exit_idx += 1
        
        return stats
    
    def calculate_densenet(self) -> List[ExitTransferStats]:
        """DenseNet"""
        model = self.model
        stats = []
        
        with torch.no_grad():
            x = torch.zeros(*self.input_size).to(self.device)
            exit_idx = 0
            
            for idx, layer in enumerate(model.densenet.features):
                x = layer(x)
                if idx in model.exit_positions:
                    stats.append(ExitTransferStats(
                        exit_idx=exit_idx,
                        transfer_data_size=self._get_data_size_bytes(x),
                        transfer_data_shape=tuple(x.shape)
                    ))
                    exit_idx += 1
        
        return stats
    
    def calculate_inception_v3(self) -> List[ExitTransferStats]:
        """InceptionV3"""
        model = self.model
        stats = []
        
        with torch.no_grad():
            x = torch.zeros(*self.input_size).to(self.device)
            exit_idx = 0
            
            # Stem
            x = model.inception.Conv2d_1a_3x3(x)
            x = model.inception.Conv2d_2a_3x3(x)
            x = model.inception.Conv2d_2b_3x3(x)
            x = torch.nn.functional.max_pool2d(x, kernel_size=3, stride=2)
            x = model.inception.Conv2d_3b_1x1(x)
            x = model.inception.Conv2d_4a_3x3(x)
            x = torch.nn.functional.max_pool2d(x, kernel_size=3, stride=2)
            
            stats.append(ExitTransferStats(
                exit_idx=exit_idx,
                transfer_data_size=self._get_data_size_bytes(x),
                transfer_data_shape=tuple(x.shape)
            ))
            exit_idx += 1
            
            # Mixed blocks
            mixed_blocks = ['Mixed_5b', 'Mixed_5c', 'Mixed_5d',
                           'Mixed_6a', 'Mixed_6b', 'Mixed_6c', 'Mixed_6d', 'Mixed_6e',
                           'Mixed_7a', 'Mixed_7b', 'Mixed_7c']
            
            for block_name in mixed_blocks:
                if hasattr(model.inception, block_name):
                    block = getattr(model.inception, block_name)
                    x = block(x)
                    stats.append(ExitTransferStats(
                        exit_idx=exit_idx,
                        transfer_data_size=self._get_data_size_bytes(x),
                        transfer_data_shape=tuple(x.shape)
                    ))
                    exit_idx += 1
        
        return stats
    
    def calculate_inception_generic(self) -> List[ExitTransferStats]:
        """InceptionV4 / InceptionResNetV2"""
        model = self.model
        stats = []
        
        with torch.no_grad():
            x = torch.zeros(*self.input_size).to(self.device)
            exit_idx = 0
            
            # 获取出口位置
            if hasattr(model, 'exit_indices'):
                # InceptionResNetV2 使用动态出口位置
                exit_positions = model.exit_indices
            elif hasattr(model, 'exits_num'):
                # InceptionV4 使用固定出口位置
                exit_positions = list(range(3, 7)) + [7] + list(range(8, 15)) + [15] + list(range(16, 19))
            else:
                exit_positions = []
            
            features = getattr(model.inception, 'features', None)
            if features is not None:
                for idx, layer in enumerate(features):
                    x = layer(x)
                    if idx in exit_positions:
                        stats.append(ExitTransferStats(
                            exit_idx=exit_idx,
                            transfer_data_size=self._get_data_size_bytes(x),
                            transfer_data_shape=tuple(x.shape)
                        ))
                        exit_idx += 1
            else:
                for idx, layer in enumerate(model.inception.children()):
                    x = layer(x)
                    if idx in exit_positions:
                        stats.append(ExitTransferStats(
                            exit_idx=exit_idx,
                            transfer_data_size=self._get_data_size_bytes(x),
                            transfer_data_shape=tuple(x.shape)
                        ))
                        exit_idx += 1
        
        return stats
    
    def calculate(self) -> List[ExitTransferStats]:
        """自动检测模型类型并计算"""
        model_class = self.model.__class__.__name__
        
        # 优先匹配 Inception，避免 InceptionResNetV2 误匹配到 ResNet
        if 'InceptionV3' in model_class:
            return self.calculate_inception_v3()
        elif 'Inception' in model_class:
            return self.calculate_inception_generic()
        elif 'Resnet' in model_class or 'ResNet' in model_class:
            return self.calculate_resnet()
        elif 'ViT' in model_class:
            return self.calculate_vit()
        elif 'SqueezeNet' in model_class:
            return self.calculate_squeezenet()
        elif 'MobileNet' in model_class:
            return self.calculate_mobilenet()
        elif 'DenseNet' in model_class:
            return self.calculate_densenet()
        else:
            raise ValueError(f"Unsupported model type: {model_class}")
    
    def print_stats(self, stats: List[ExitTransferStats]):
        """打印统计信息"""
        print("=" * 70)
        print(f"{'Multi-Exit Network Data Transfer Statistics':^70}")
        print("=" * 70)
        print(f"{'Exit':<10} {'Transfer Size':>20} {'Shape':>35}")
        print("-" * 70)
        
        for s in stats:
            size_kb = s.transfer_data_size / 1024
            shape_str = str(s.transfer_data_shape)
            print(f"{s.exit_idx:<10} {size_kb:>18.2f} KB {shape_str:>35}")
        
        print("=" * 70)


if __name__ == "__main__":
    # 测试示例
    import sys
    sys.path.append('/home/lzc/src/multi_exits_networks')
    from src.models import load_model
    
    print("\n" + "=" * 70)
    print("Testing ME_Resnet34")
    model, _, _ = load_model('Resnet34', num_classes=10)
    model.eval()
    
    calculator = MultiExitTransferCalculator(model, input_size=(1, 3, 224, 224))
    stats = calculator.calculate()
    calculator.print_stats(stats)
    
    print("\n" + "=" * 70)
    print("Testing ME_ViT")
    model, _, _ = load_model('vit_b16_244', num_classes=10)
    model.eval()
    
    calculator = MultiExitTransferCalculator(model, input_size=(1, 3, 224, 224))
    stats = calculator.calculate()
    calculator.print_stats(stats)
