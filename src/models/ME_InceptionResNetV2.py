import time
import torch
import torch.nn as nn
import torch.nn.functional as F

class ME_InceptionResNetV2(nn.Module):
    def __init__(self, inceptionresnet_model, num_classes=10):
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
            # InceptionResNetV2 需要 299x299 输入
            x = torch.zeros(1, 3, 299, 299)
            features = getattr(self.inception, 'features', None)
            if features is None:
                # 回落到遍历子模块
                layers = list(self.inception.children())
                for idx, layer in enumerate(layers):
                    x = layer(x)
                    # 跳过前2个 stem 层,从第3个开始作为出口
                    if idx >= 2 and x.dim() == 4:  # 确保是4D tensor (B,C,H,W)
                        indices.append(idx)
                        channels.append(x.shape[1])
            else:
                for idx, layer in enumerate(features):
                    x = layer(x)
                    # 跳过 stem,从实际 Inception 块开始
                    if idx >= 2 and x.dim() == 4:
                        indices.append(idx)
                        channels.append(x.shape[1])
        
        # 限制出口数量(避免过多)
        if len(indices) > 15:
            # 每隔一个取一个出口
            indices = indices[::2]
            channels = channels[::2]
        
        return indices, channels

    def forward_train(self, x):
        outputs = []
        exit_idx = 0
        
        features = getattr(self.inception, 'features', None)
        if features is not None:
            for idx, layer in enumerate(features):
                x = layer(x)
                if idx in self.exit_indices:
                    out = self.exit_heads[exit_idx](x)
                    outputs.append(out[:, None, :])
                    exit_idx += 1
        else:
            # 回落到按 child 模块遍历（兼容性措施）
            for idx, layer in enumerate(self.inception.children()):
                x = layer(x)
                if idx in self.exit_indices:
                    out = self.exit_heads[exit_idx](x)
                    outputs.append(out[:, None, :])
                    exit_idx += 1

        return torch.cat(outputs, dim=1)

    def forward(self, x, layer_runtimes):
        """推理时使用，记录每层运行时间"""
        layer_runtimes.append(time.time())
        
        features = getattr(self.inception, 'features', None)
        if features is not None:
            for layer in features:
                x = layer(x)
                layer_runtimes.append(time.time())
        else:
            for layer in self.inception.children():
                x = layer(x)
                layer_runtimes.append(time.time())
        
        return x

    def exit(self, x, exit_idx):
        return self.exit_heads[exit_idx](x)
