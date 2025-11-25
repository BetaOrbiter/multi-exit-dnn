import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.inception_resnet_v2 import InceptionResNetV2

class ME_InceptionResNetV2(nn.Module):
    def __init__(self, inceptionresnet_model: InceptionResNetV2, num_classes=10):
        super(ME_InceptionResNetV2, self).__init__()
        self.inception = inceptionresnet_model

        # 动态获取出口数和通道数
        self.exit_indices, self.exit_channels = self._analyze_structure()
        self.exits_num = len(self.exit_channels)
        
        self.exit_heads = nn.ModuleList()
        for channels in self.exit_channels:
            exit_head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Dropout(0.2),
                nn.Linear(channels, num_classes)
            )
            self.exit_heads.append(exit_head)

    def _analyze_structure(self):
        """动态分析模型结构获取出口位置和通道数"""
        indices = []
        channels = []
        with torch.no_grad():
            x = torch.zeros(1, 3, 299, 299)
            for idx, layer in enumerate(self.inception.features):
                x = layer(x)
                # 在每个模块后添加出口
                if idx >= 2:  # 跳过 stem
                    indices.append(idx)
                    channels.append(x.shape[1])
        return indices, channels

    def forward_train(self, x):
        outputs = []
        exit_idx = 0
        
        for idx, layer in enumerate(self.inception.features):
            x = layer(x)
            if idx in self.exit_indices:
                out = self.exit_heads[exit_idx](x)
                outputs.append(out[:, None, :])
                exit_idx += 1
        
        return torch.cat(outputs, dim=1)

    def forward(self, x, layer_runtimes):
        """推理时使用，记录每层运行时间"""
        layer_runtimes.append(time.time())
        
        for layer in self.inception.features:
            x = layer(x)
            layer_runtimes.append(time.time())
        
        return x

    def exit(self, x, exit_idx):
        return self.exit_heads[exit_idx](x)
