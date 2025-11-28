import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.squeezenet import SqueezeNet
    

class ME_SqueezeNet1_0(nn.Module):
    def __init__(self, squeezenet_model: SqueezeNet, num_classes=10, dropout=0.2):
        super(ME_SqueezeNet1_0, self).__init__()
        self.squeezenet = squeezenet_model
        
        # 动态获取每层输出通道数
        self.eid_dict, self.channels = self._analyze_structure()
        self.exits_num = len(self.eid_dict)
        
        # 创建出口头
        self.exit_heads = nn.ModuleList()
        for in_channels in self.channels:
            final_conv = nn.Conv2d(in_channels, num_classes, kernel_size=1)
            classifier = nn.Sequential(
                nn.Dropout(p=dropout), 
                final_conv, 
                nn.ReLU(inplace=True), 
                nn.AdaptiveAvgPool2d((1, 1))
            )
            self.exit_heads.append(classifier)
    
    def _analyze_structure(self):
        """动态分析 SqueezeNet 结构获取出口位置和通道数"""
        exit_positions = []
        exit_channels = []
        
        with torch.no_grad():
            x = torch.zeros(1, 3, 224, 224)
            for idx, layer in enumerate(self.squeezenet.features):
                x = layer(x)
                # 在每个 Fire 模块后设置出口(跳过前3层和MaxPool层)
                if idx >= 3 and not isinstance(layer, nn.MaxPool2d):
                    exit_positions.append(idx)
                    exit_channels.append(x.shape[1])
        
        return exit_positions, exit_channels
        
    def exit(self, x, exit_idx):
        return torch.flatten(self.exit_heads[exit_idx](x), 1)
    
    def forward(self, x, layer_runtimes):
        layer_runtimes.append(time.time())
        for layer in self.squeezenet.features:
            x = layer(x)
            layer_runtimes.append(time.time())
        return x

    def forward_train(self, x):
        out = []
        exit_map_idx = 0  # 出口索引计数器
        
        for idx, layer in enumerate(self.squeezenet.features):
            x = layer(x)
            # 如果当前层索引在出口位置列表中
            if idx in self.eid_dict:
                out.append(self.exit(x, exit_map_idx)[:, None, :])
                exit_map_idx += 1
        
        return torch.cat(out, dim=1)