import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.inception_v4 import InceptionV4

class ME_InceptionV4(nn.Module):
    def __init__(self, inception_model: InceptionV4, num_classes=10):
        super(ME_InceptionV4, self).__init__()
        self.inception = inception_model
        
        # InceptionV4 结构：
        # features[0-2]: stem
        # features[3-6]: inception_a blocks (4个)
        # features[7]: reduction_a
        # features[8-14]: inception_b blocks (7个)
        # features[15]: reduction_b
        # features[16-18]: inception_c blocks (3个)
        
        self.exits_num = 16
        self.exit_heads = nn.ModuleList()
        
        # 动态获取每个出口的通道数
        exit_channels = self._get_exit_channels()
        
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
        # 使用一个 dummy input 来获取通道数
        with torch.no_grad():
            x = torch.zeros(1, 3, 299, 299)
            # Stem
            x = self.inception.features[0](x)
            x = self.inception.features[1](x)
            x = self.inception.features[2](x)
            # Inception-A blocks (4个)
            for i in range(3, 7):
                x = self.inception.features[i](x)
                channels.append(x.shape[1])
            # Reduction-A
            x = self.inception.features[7](x)
            channels.append(x.shape[1])
            # Inception-B blocks (7个)
            for i in range(8, 15):
                x = self.inception.features[i](x)
                channels.append(x.shape[1])
            # Reduction-B
            x = self.inception.features[15](x)
            channels.append(x.shape[1])
            # Inception-C blocks (3个)
            for i in range(16, 19):
                x = self.inception.features[i](x)
                channels.append(x.shape[1])
        return channels
    
    def forward_train(self, x):
        """训练时使用，返回所有出口的输出"""
        outputs = []
        exit_idx = 0
        
        # Stem
        x = self.inception.features[0](x)
        x = self.inception.features[1](x)
        x = self.inception.features[2](x)
        
        # Inception-A blocks (4个)
        for i in range(3, 7):
            x = self.inception.features[i](x)
            out = self.exit_heads[exit_idx](x)
            outputs.append(out[:, None, :])
            exit_idx += 1
        
        # Reduction-A
        x = self.inception.features[7](x)
        out = self.exit_heads[exit_idx](x)
        outputs.append(out[:, None, :])
        exit_idx += 1
        
        # Inception-B blocks (7个)
        for i in range(8, 15):
            x = self.inception.features[i](x)
            out = self.exit_heads[exit_idx](x)
            outputs.append(out[:, None, :])
            exit_idx += 1
        
        # Reduction-B
        x = self.inception.features[15](x)
        out = self.exit_heads[exit_idx](x)
        outputs.append(out[:, None, :])
        exit_idx += 1
        
        # Inception-C blocks (3个)
        for i in range(16, 19):
            x = self.inception.features[i](x)
            out = self.exit_heads[exit_idx](x)
            outputs.append(out[:, None, :])
            exit_idx += 1
        
        return torch.cat(outputs, dim=1)
    
    def forward(self, x, layer_runtimes):
        """推理时使用，支持早退出"""
        layer_runtimes.append(time.time())
        exit_idx = 0
        
        # Stem
        x = self.inception.features[0](x)
        x = self.inception.features[1](x)
        x = self.inception.features[2](x)
        layer_runtimes.append(time.time())
        
        # Inception-A blocks (4个)
        for i in range(3, 7):
            x = self.inception.features[i](x)
            layer_runtimes.append(time.time())
            exit_idx += 1
        
        # Reduction-A
        x = self.inception.features[7](x)
        layer_runtimes.append(time.time())
        exit_idx += 1
        
        # Inception-B blocks (7个)
        for i in range(8, 15):
            x = self.inception.features[i](x)
            layer_runtimes.append(time.time())
            exit_idx += 1
        
        # Reduction-B
        x = self.inception.features[15](x)
        layer_runtimes.append(time.time())
        exit_idx += 1
        
        # Inception-C blocks (3个)
        for i in range(16, 19):
            x = self.inception.features[i](x)
            layer_runtimes.append(time.time())
            exit_idx += 1
        
        return x
    
    def exit(self, x, exit_idx):
        """获取指定出口的输出"""
        return self.exit_heads[exit_idx](x)
