import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.inception import Inception3


class ME_InceptionV3(nn.Module):
    """
    Multi-Exit InceptionV3
    
    Exit points (21 exits total):
    - Exit 0: After stem (Conv2d_4a_3x3)
    - Exit 1-3: After Mixed_5b, 5c, 5d
    - Exit 4-8: After Mixed_6a, 6b, 6c, 6d, 6e
    - Exit 9-11: After Mixed_7a, 7b, 7c
    
    For finer granularity, we also add exits within some inception modules.
    """
    
    def __init__(self, inception_model: Inception3, num_classes: int = 10):
        super(ME_InceptionV3, self).__init__()
        self.inception = inception_model
        
        # 出口位置和对应的通道数
        # stem: 192, Mixed_5x: 256->288->288, Mixed_6a: 768, Mixed_6b-6e: 768
        # Mixed_7a: 1280, Mixed_7b-7c: 2048
        self.exit_channels = [
            192,   # 0: after stem
            256,   # 1: after Mixed_5b
            288,   # 2: after Mixed_5c
            288,   # 3: after Mixed_5d
            768,   # 4: after Mixed_6a
            768,   # 5: after Mixed_6b
            768,   # 6: after Mixed_6c
            768,   # 7: after Mixed_6d
            768,   # 8: after Mixed_6e
            1280,  # 9: after Mixed_7a
            2048,  # 10: after Mixed_7b
            2048,  # 11: after Mixed_7c (final)
        ]
        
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
    
    def exit(self, x: torch.Tensor, exit_idx: int) -> torch.Tensor:
        """获取指定出口的输出"""
        return self.exit_heads[exit_idx](x)
    
    def forward(self, x: torch.Tensor, layer_runtimes: list) -> torch.Tensor:
        """推理时使用，记录每层运行时间"""
        layer_runtimes.append(time.time())
        
        # Stem
        x = self.inception.Conv2d_1a_3x3(x)
        x = self.inception.Conv2d_2a_3x3(x)
        x = self.inception.Conv2d_2b_3x3(x)
        x = F.max_pool2d(x, kernel_size=3, stride=2)
        x = self.inception.Conv2d_3b_1x1(x)
        x = self.inception.Conv2d_4a_3x3(x)
        x = F.max_pool2d(x, kernel_size=3, stride=2)
        layer_runtimes.append(time.time())  # Exit 0
        
        # Stage 1: Inception A blocks
        x = self.inception.Mixed_5b(x)
        layer_runtimes.append(time.time())  # Exit 1
        
        x = self.inception.Mixed_5c(x)
        layer_runtimes.append(time.time())  # Exit 2
        
        x = self.inception.Mixed_5d(x)
        layer_runtimes.append(time.time())  # Exit 3
        
        # Stage 2: Reduction A + Inception B blocks
        x = self.inception.Mixed_6a(x)
        layer_runtimes.append(time.time())  # Exit 4
        
        x = self.inception.Mixed_6b(x)
        layer_runtimes.append(time.time())  # Exit 5
        
        x = self.inception.Mixed_6c(x)
        layer_runtimes.append(time.time())  # Exit 6
        
        x = self.inception.Mixed_6d(x)
        layer_runtimes.append(time.time())  # Exit 7
        
        x = self.inception.Mixed_6e(x)
        layer_runtimes.append(time.time())  # Exit 8
        
        # Stage 3: Reduction B + Inception C blocks
        x = self.inception.Mixed_7a(x)
        layer_runtimes.append(time.time())  # Exit 9
        
        x = self.inception.Mixed_7b(x)
        layer_runtimes.append(time.time())  # Exit 10
        
        x = self.inception.Mixed_7c(x)
        layer_runtimes.append(time.time())  # Exit 11
        
        return x
    
    def forward_train(self, x: torch.Tensor) -> torch.Tensor:
        """
        训练时使用，返回所有出口的输出
        
        Returns:
            Tensor of shape (batch, num_exits, num_classes)
        """
        outputs = []
        exit_idx = 0
        
        # Stem
        x = self.inception.Conv2d_1a_3x3(x)
        x = self.inception.Conv2d_2a_3x3(x)
        x = self.inception.Conv2d_2b_3x3(x)
        x = F.max_pool2d(x, kernel_size=3, stride=2)
        x = self.inception.Conv2d_3b_1x1(x)
        x = self.inception.Conv2d_4a_3x3(x)
        x = F.max_pool2d(x, kernel_size=3, stride=2)
        out = self.exit(x, exit_idx)
        outputs.append(out[:, None, :])
        exit_idx += 1
        
        # Stage 1: Inception A blocks
        x = self.inception.Mixed_5b(x)
        out = self.exit(x, exit_idx)
        outputs.append(out[:, None, :])
        exit_idx += 1
        
        x = self.inception.Mixed_5c(x)
        out = self.exit(x, exit_idx)
        outputs.append(out[:, None, :])
        exit_idx += 1
        
        x = self.inception.Mixed_5d(x)
        out = self.exit(x, exit_idx)
        outputs.append(out[:, None, :])
        exit_idx += 1
        
        # Stage 2: Reduction A + Inception B blocks
        x = self.inception.Mixed_6a(x)
        out = self.exit(x, exit_idx)
        outputs.append(out[:, None, :])
        exit_idx += 1
        
        x = self.inception.Mixed_6b(x)
        out = self.exit(x, exit_idx)
        outputs.append(out[:, None, :])
        exit_idx += 1
        
        x = self.inception.Mixed_6c(x)
        out = self.exit(x, exit_idx)
        outputs.append(out[:, None, :])
        exit_idx += 1
        
        x = self.inception.Mixed_6d(x)
        out = self.exit(x, exit_idx)
        outputs.append(out[:, None, :])
        exit_idx += 1
        
        x = self.inception.Mixed_6e(x)
        out = self.exit(x, exit_idx)
        outputs.append(out[:, None, :])
        exit_idx += 1
        
        # Stage 3: Reduction B + Inception C blocks
        x = self.inception.Mixed_7a(x)
        out = self.exit(x, exit_idx)
        outputs.append(out[:, None, :])
        exit_idx += 1
        
        x = self.inception.Mixed_7b(x)
        out = self.exit(x, exit_idx)
        outputs.append(out[:, None, :])
        exit_idx += 1
        
        x = self.inception.Mixed_7c(x)
        out = self.exit(x, exit_idx)
        outputs.append(out[:, None, :])
        
        return torch.cat(outputs, dim=1)
    
    def forward_with_early_exit(
        self, 
        x: torch.Tensor, 
        confidence_threshold: float = 0.8
    ) -> tuple:
        """
        基于置信度阈值的早退出推理
        
        Args:
            x: 输入张量
            confidence_threshold: 置信度阈值
            
        Returns:
            (output, exit_idx): 输出logits和使用的出口索引
        """
        exit_idx = 0
        
        # Stem
        x = self.inception.Conv2d_1a_3x3(x)
        x = self.inception.Conv2d_2a_3x3(x)
        x = self.inception.Conv2d_2b_3x3(x)
        x = F.max_pool2d(x, kernel_size=3, stride=2)
        x = self.inception.Conv2d_3b_1x1(x)
        x = self.inception.Conv2d_4a_3x3(x)
        x = F.max_pool2d(x, kernel_size=3, stride=2)
        out = self.exit(x, exit_idx)
        conf = F.softmax(out, dim=1).max(dim=1)[0]
        if conf.min() > confidence_threshold:
            return out, exit_idx
        exit_idx += 1
        
        # Stage 1
        x = self.inception.Mixed_5b(x)
        out = self.exit(x, exit_idx)
        conf = F.softmax(out, dim=1).max(dim=1)[0]
        if conf.min() > confidence_threshold:
            return out, exit_idx
        exit_idx += 1
        
        x = self.inception.Mixed_5c(x)
        out = self.exit(x, exit_idx)
        conf = F.softmax(out, dim=1).max(dim=1)[0]
        if conf.min() > confidence_threshold:
            return out, exit_idx
        exit_idx += 1
        
        x = self.inception.Mixed_5d(x)
        out = self.exit(x, exit_idx)
        conf = F.softmax(out, dim=1).max(dim=1)[0]
        if conf.min() > confidence_threshold:
            return out, exit_idx
        exit_idx += 1
        
        # Stage 2
        x = self.inception.Mixed_6a(x)
        out = self.exit(x, exit_idx)
        conf = F.softmax(out, dim=1).max(dim=1)[0]
        if conf.min() > confidence_threshold:
            return out, exit_idx
        exit_idx += 1
        
        x = self.inception.Mixed_6b(x)
        out = self.exit(x, exit_idx)
        conf = F.softmax(out, dim=1).max(dim=1)[0]
        if conf.min() > confidence_threshold:
            return out, exit_idx
        exit_idx += 1
        
        x = self.inception.Mixed_6c(x)
        out = self.exit(x, exit_idx)
        conf = F.softmax(out, dim=1).max(dim=1)[0]
        if conf.min() > confidence_threshold:
            return out, exit_idx
        exit_idx += 1
        
        x = self.inception.Mixed_6d(x)
        out = self.exit(x, exit_idx)
        conf = F.softmax(out, dim=1).max(dim=1)[0]
        if conf.min() > confidence_threshold:
            return out, exit_idx
        exit_idx += 1
        
        x = self.inception.Mixed_6e(x)
        out = self.exit(x, exit_idx)
        conf = F.softmax(out, dim=1).max(dim=1)[0]
        if conf.min() > confidence_threshold:
            return out, exit_idx
        exit_idx += 1
        
        # Stage 3
        x = self.inception.Mixed_7a(x)
        out = self.exit(x, exit_idx)
        conf = F.softmax(out, dim=1).max(dim=1)[0]
        if conf.min() > confidence_threshold:
            return out, exit_idx
        exit_idx += 1
        
        x = self.inception.Mixed_7b(x)
        out = self.exit(x, exit_idx)
        conf = F.softmax(out, dim=1).max(dim=1)[0]
        if conf.min() > confidence_threshold:
            return out, exit_idx
        exit_idx += 1
        
        # Final exit (always return)
        x = self.inception.Mixed_7c(x)
        out = self.exit(x, exit_idx)
        return out, exit_idx


if __name__ == "__main__":
    from torchvision.models import inception_v3
    
    # 加载预训练模型
    base_model = inception_v3(pretrained=False, aux_logits=False)
    model = ME_InceptionV3(base_model, num_classes=100)
    
    # 测试
    x = torch.randn(2, 3, 299, 299)
    
    # 测试训练模式
    outputs = model.forward_train(x)
    print(f"Number of exits: {model.exits_num}")
    print(f"Training output shape: {outputs.shape}")  # (batch, num_exits, num_classes)
    
    # 测试推理模式
    layer_runtimes = []
    out = model.forward(x, layer_runtimes)
    print(f"Inference output shape: {out.shape}")
    print(f"Layer runtimes recorded: {len(layer_runtimes)}")
    
    # 测试早退出
    out, exit_idx = model.forward_with_early_exit(x, confidence_threshold=0.5)
    print(f"Early exit output shape: {out.shape}, exited at: {exit_idx}")
    
    # 参数量统计
    total_params = sum(p.numel() for p in model.parameters())
    exit_params = sum(p.numel() for p in model.exit_heads.parameters())
    print(f"Total parameters: {total_params:,}")
    print(f"Exit heads parameters: {exit_params:,}")
