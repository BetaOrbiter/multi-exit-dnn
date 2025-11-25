import time
import torch
import torch.nn as nn
import torch.nn.functional as F

class ME_InceptionResNetV2(nn.Module):
    def __init__(self, inceptionresnet_model, num_classes=10):
        super(ME_InceptionResNetV2, self).__init__()
        # 接受任意 backbone 实例（不再依赖具体类型注解）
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
            # 使用合理的输入尺寸（Inception 系列通常 299）
            x = torch.zeros(1, 3, 299, 299)
            # 尽量兼容不同实现，优先使用 features 属性
            features = getattr(self.inception, 'features', None)
            if features is None:
                # 有些实现把块放在 module 列表中，尝试遍历命名模块
                for idx, layer in enumerate(self.inception.children()):
                    x = layer(x)
                    if idx >= 2:  # 跳过前几个 stem 层
                        indices.append(idx)
                        channels.append(x.shape[1])
            else:
                for idx, layer in enumerate(features):
                    x = layer(x)
                    if idx >= 2:  # 跳过 stem
                        indices.append(idx)
                        channels.append(x.shape[1])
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
