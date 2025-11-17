import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import VisionTransformer

class ME_ViT_B16_224(nn.Module):
    def __init__(self, vit_model : VisionTransformer, num_classes = 10):
        super(ME_ViT_B16_224, self).__init__()
        self.vit = vit_model
        self.exit_heads = []
        self.exits_num = 24
        self.embed_dim = self.vit.embed_dim
        for i in range(self.exits_num):
            self.exit_heads += [nn.Linear(self.embed_dim, num_classes)]
        self.exit_heads = nn.Sequential(*self.exit_heads)
        # self.vit.head = nn.Linear(self.embed_dim, num_classes)
    
    def exit(self, x, exit_idx):
        x = self.vit.norm(x)
        if self.vit.attn_pool is not None:
            x = self.vit.attn_pool(x)
        elif self.vit.global_pool == 'avg' or exit_idx<=5*2+1:
            x = x[:, self.vit.num_prefix_tokens:].mean(dim=1)
        elif self.vit.global_pool:
            x = x[:, 0]  # class token
        x = self.vit.fc_norm(x)
        x = self.vit.head_drop(x)
        return self.exit_heads[exit_idx](x)
    
    # def forward(self, x, end_layer):
    #     # 12 layers, you can modify it if you want another exit list
    #     eid_dict = {str(key) : key//2 for key in range(self.exits_num+1)}
        
    #     x = self.vit.patch_embed(x)
    #     x = self.vit._pos_embed(x)
    #     x = self.vit.norm_pre(x)
        
    #     # Backbone forward
    #     x = self.vit.blocks[:eid_dict[str(end_layer)]](x)
    #     if end_layer%2 == 1:
    #         block = self.vit.blocks[eid_dict[str(end_layer)]]
    #         x = x + block.drop_path1(block.ls1(block.attn(block.norm1(x))))
        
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
        
        x = self.vit.patch_embed(x)
        x = self.vit._pos_embed(x)
        x = self.vit.norm_pre(x)
        
        # Backbone forward
        layer_runtimes.append(time.time())

        for idx, block in enumerate(self.vit.blocks):
            x = x + block.drop_path1(block.ls1(block.attn(block.norm1(x))))
            layer_runtimes.append(time.time())
            x = x + block.drop_path2(block.ls2(block.mlp(block.norm2(x))))
            layer_runtimes.append(time.time())
        return x
    
    def forward_train(self, x):
        x = self.vit.patch_embed(x)
        x = self.vit._pos_embed(x)
        x = self.vit.norm_pre(x)
        
        out = []
        for idx, block in enumerate(self.vit.blocks):
            x = x + block.drop_path1(block.ls1(block.attn(block.norm1(x))))
            out.append(self.exit(x, exit_idx=idx*2)[:, None, :])
            x = x + block.drop_path2(block.ls2(block.mlp(block.norm2(x))))
            out.append(self.exit(x, exit_idx=idx*2+1)[:, None, :])
        
        return torch.cat(out, dim=1)