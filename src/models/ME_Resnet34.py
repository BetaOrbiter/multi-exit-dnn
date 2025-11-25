import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.resnet import ResNet
    
class ME_Resnet34(nn.Module):
    def __init__(self, resnet_model: ResNet, num_classes=10):
        super(ME_Resnet34, self).__init__()
        self.resnet = resnet_model
        self.exits_num = 17  # 16+1
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # 使用 nn.ModuleList 存储 blocks
        self.layer_names = [f'layer{_+1}' for _ in range(4)]
        self.blocks = nn.ModuleList()
        for layer_name in self.layer_names:
            layer = getattr(self.resnet, layer_name)
            for block in layer:
                self.blocks.append(block)
        
        # 动态获取通道数，使用 nn.ModuleList
        self.exit_heads = nn.ModuleList()
        # 第一个出口在 stem 后，通道数为第一个 block 的输入通道
        first_channels = self.blocks[0].conv1.in_channels
        self.exit_heads.append(nn.Linear(first_channels, num_classes))
        
        # 后续出口在每个 block 后
        for block in self.blocks:
            # 获取 block 输出通道数
            if hasattr(block, 'conv2'):
                out_channels = block.conv2.out_channels
            else:
                out_channels = block.conv1.out_channels
            self.exit_heads.append(nn.Linear(out_channels, num_classes))
        
    def exit(self, x, exit_idx):
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.exit_heads[exit_idx](x)
    
    def forward_train(self, x):
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)
        
        out = []
        out.append(self.exit(x, 0)[:, None, :])
        for idx, block in enumerate(self.blocks):
            x = block(x)
            out.append(self.exit(x, idx + 1)[:, None, :])

        return torch.cat(out, dim=1)
    
    def forward(self, x, layer_runtimes):
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)
        
        layer_runtimes.append(time.time())
        for block in self.blocks:
            x = block(x)
            layer_runtimes.append(time.time())
        return x
