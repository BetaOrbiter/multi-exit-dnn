import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.densenet import DenseNet

class ME_DenseNet(nn.Module):
    def __init__(self, densenet_model: DenseNet, num_classes=10):
        super(ME_DenseNet, self).__init__()
        self.densenet = densenet_model
        
        # 出口位置：在每个 denseblock 和 transition 后
        # features[4]: denseblock1, [5]: transition1
        # features[6]: denseblock2, [7]: transition2
        # features[8]: denseblock3, [9]: transition3
        # features[10]: denseblock4
        self.exit_positions = [4, 5, 6, 7, 8, 9, 10]
        self.exits_num = len(self.exit_positions)
        
        # 动态获取通道数
        exit_channels = self._get_exit_channels()
        
        self.exit_heads = nn.ModuleList()
        for channels in exit_channels:
            exit_head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Dropout(0.2),
                nn.Linear(channels, num_classes)
            )
            self.exit_heads.append(exit_head)

    def _get_exit_channels(self):
        """动态获取各出口的通道数"""
        channels = []
        with torch.no_grad():
            x = torch.zeros(1, 3, 224, 224)
            for idx, layer in enumerate(self.densenet.features):
                x = layer(x)
                if idx in self.exit_positions:
                    channels.append(x.shape[1])
        return channels

    def forward_train(self, x):
        outputs = []
        exit_idx = 0
        
        for idx, layer in enumerate(self.densenet.features):
            x = layer(x)
            if idx in self.exit_positions:
                out = self.exit_heads[exit_idx](x)
                outputs.append(out[:, None, :])
                exit_idx += 1
        
        return torch.cat(outputs, dim=1)

    def forward(self, x, layer_runtimes):
        """推理时使用，记录每层运行时间"""
        layer_runtimes.append(time.time())
        
        for layer in self.densenet.features:
            x = layer(x)
            layer_runtimes.append(time.time())
        
        return x

    def exit(self, x, exit_idx):
        return self.exit_heads[exit_idx](x)
