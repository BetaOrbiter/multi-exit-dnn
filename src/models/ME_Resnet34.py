import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import VisionTransformer
from torchvision.models.resnet import ResNet
    
class ME_Resnet34(nn.Module):
    def __init__(self, resnet_model : ResNet, num_classes = 10):
        super(ME_Resnet34, self).__init__()
        self.resnet = resnet_model
        self.exit_heads = []
        self.exits_num = 17 # 16+1
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # layers
        self.layer_names = [f'layer{_+1}' for _ in range(4)]
        self.blocks = []
        for layer_name in self.layer_names:
            layer = getattr(self.resnet, layer_name)
            for block in layer:
                self.blocks.append(block)
        for block in self.blocks:
            self.exit_heads += [nn.Linear(block.conv1.in_channels, num_classes)]
        self.exit_heads += [nn.Linear(self.blocks[-1].conv1.in_channels, num_classes)]
        self.exit_heads = nn.Sequential(*self.exit_heads)
        
    def exit(self, x, exit_idx):
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.exit_heads[exit_idx](x)
    
    # def forward(self, x, end_layer):
    #     eid_dict = {str(key+1) : key for key in range(self.exits_num+1)}
    #     eid_dict['0'] = 0
        
    #     x = self.resnet.conv1(x)
    #     x = self.resnet.bn1(x)
    #     x = self.resnet.relu(x)
    #     x = self.resnet.maxpool(x)
        
    #     # Backbone forward
    #     for block_id in range(eid_dict[str(end_layer)]):
    #         x = self.blocks[block_id](x)
    #     if end_layer < self.exits_num:
    #         begin_time = time.time()
    #         ex = self.exit(x, end_layer-1)
    #         ex = F.softmax(ex, dim=1)
    #         end_time = time.time()
    #         return x, ex, end_time - begin_time
    #     else:
    #         begin_time = time.time()
    #         x = self.exit(x, end_layer-1)
    #         end_time = time.time()
    #         return False, x, end_time - begin_time
        
    def forward_train(self, x):
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)
        
        out = []
        out.append(self.exit(x, 0)[:, None, :])
        for idx, block in enumerate(self.blocks):
            x = block(x)
            out.append(self.exit(x, idx+1)[:, None, :])

        return torch.cat(out, dim=1)
    
    def forward(self, x, layer_runtimes):
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)
        
        layer_runtimes.append(time.time())
        for _, block in enumerate(self.blocks):
            x = block(x)
            layer_runtimes.append(time.time())
