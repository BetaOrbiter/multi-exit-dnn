import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import VisionTransformer
from torchvision.models.squeezenet import SqueezeNet
    

class ME_SqueezeNet1_0(nn.Module):
    def __init__(self, SqueezeNet : SqueezeNet, num_classes = 10, dropout = 0.2):
        super(ME_SqueezeNet1_0, self).__init__()
        self.SqueezeNet = SqueezeNet
        self.exit_heads = []
        self.eid_dict = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
        self.channels = [3, 96, 96, 96, 128, 128, 256, 256, 256,384, 384, 512, 512, 512]
        self.exits_num = len(self.eid_dict)
        
        # Create exit_heads
        self.exit_heads = []
        for exit_id in self.eid_dict:
            in_channels = self.channels[exit_id]
            final_conv = nn.Conv2d(in_channels, num_classes, kernel_size=1)
            classifier = nn.Sequential(
                nn.Dropout(p=dropout), final_conv, nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d((1, 1))
            )
            self.exit_heads.append(classifier)
        self.exit_heads = nn.Sequential(*self.exit_heads)
        
    def exit(self, x, exit_idx):
        return torch.flatten(self.exit_heads[exit_idx](x), 1)
    
    # def forward(self, x, end_layer):
    #     # Backbone forward
    #     for layer in self.SqueezeNet.features[:self.eid_dict[end_layer-1]]:
    #         x = layer(x)
            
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
        
    def forward(self, x, layer_runtimes):
        layer_runtimes.append(time.time())
        for layer in self.SqueezeNet.features:
            x = layer(x)
            layer_runtimes.append(time.time())


    def forward_train(self, x):
        out = []
        for idx, layer in enumerate(self.SqueezeNet.features):
            if idx in self.eid_dict:
                out.append(self.exit(x, self.eid_dict.index(idx))[:, None, :]) 
            x = layer(x)
        if len(self.SqueezeNet.features) in self.eid_dict:
            out.append(self.exit(x, self.eid_dict.index(len(self.SqueezeNet.features)))[:, None, :])
        return torch.cat(out, dim=1)