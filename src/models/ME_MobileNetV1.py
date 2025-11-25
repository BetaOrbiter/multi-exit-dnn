import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.mobilenetv2 import MobileNetV2


class ME_MobileNetV2(nn.Module):
    """
    Multi-Exit MobileNetV2
    注意：此类使用 MobileNetV2 作为骨干网络
    """
    def __init__(self, mobilenet_model: MobileNetV2, num_classes=10):
        super(ME_MobileNetV2, self).__init__()
        self.mobilenet = mobilenet_model
        
        # 动态获取每层输出通道数
        # MobileNetV2 features 包含 19 个层
        self.exit_positions = []
        self.exit_channels = []
        
        # 遍历 features 获取通道数
        for idx, layer in enumerate(self.mobilenet.features):
            if hasattr(layer, 'out_channels'):
                out_ch = layer.out_channels
            elif hasattr(layer, 'conv') and hasattr(layer.conv[-1], 'out_channels'):
                out_ch = layer.conv[-1].out_channels
            elif hasattr(layer, 'block'):
                # InvertedResidual block
                last_conv = None
                for m in layer.modules():
                    if isinstance(m, nn.Conv2d):
                        last_conv = m
                if last_conv is not None:
                    out_ch = last_conv.out_channels
                else:
                    continue
            else:
                continue
            self.exit_positions.append(idx)
            self.exit_channels.append(out_ch)
        
        # 简化：在关键位置设置出口（stride=2 后的层）
        # MobileNetV2 典型位置: 1, 3, 6, 13, 18
        self.exit_indices = [1, 3, 6, 13, 18]
        self.exits_num = len(self.exit_indices)
        
        # 获取对应位置的通道数
        exit_channels = []
        for idx in self.exit_indices:
            layer = self.mobilenet.features[idx]
            # 获取该层输出通道
            out_ch = self._get_out_channels(layer)
            exit_channels.append(out_ch)
        
        self.exit_heads = nn.ModuleList()
        for channels in exit_channels:
            exit_head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Dropout(0.2),
                nn.Linear(channels, num_classes)
            )
            self.exit_heads.append(exit_head)
    
    def _get_out_channels(self, layer):
        """获取层的输出通道数"""
        if hasattr(layer, 'out_channels'):
            return layer.out_channels
        # InvertedResidual
        for m in reversed(list(layer.modules())):
            if isinstance(m, nn.Conv2d):
                return m.out_channels
        return 32  # 默认值

    def forward_train(self, x):
        outputs = []
        exit_idx = 0
        
        for idx, layer in enumerate(self.mobilenet.features):
            x = layer(x)
            if idx in self.exit_indices:
                out = self.exit_heads[exit_idx](x)
                outputs.append(out[:, None, :])
                exit_idx += 1
        
        return torch.cat(outputs, dim=1)

    def forward(self, x, layer_runtimes):
        layer_runtimes.append(time.time())
        for layer in self.mobilenet.features:
            x = layer(x)
            layer_runtimes.append(time.time())
        return x

    def exit(self, x, exit_idx):
        return self.exit_heads[exit_idx](x)


# 保留别名以兼容旧代码
ME_MobileNetV1 = ME_MobileNetV2
