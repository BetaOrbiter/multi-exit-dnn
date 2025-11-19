from .ME_SqueezeNet1_0 import ME_SqueezeNet1_0
from .ME_ViT_B16_224 import ME_ViT_B16_224
from .ME_Resnet34 import ME_Resnet34

from loguru import logger
import torch, timm
import torchvision.transforms as transforms

import torchvision.models

def load_model(model_name, num_classes = 10, head_path = None):
    if model_name == 'vit_b16_244':
        model = timm.create_model('vit_base_patch16_224', pretrained=True)
        data_config = timm.data.resolve_model_data_config(model)
        model = ME_ViT_B16_224(model, num_classes=num_classes)
        if head_path:
            model.exit_heads.load_state_dict(torch.load(head_path))
        logger.info('Multi-exit ViT_B16_244 is ready.')
        
        transform_train = timm.data.create_transform(**data_config, is_training=True)
        transform_test = timm.data.create_transform(**data_config, is_training=False)
    elif model_name == 'Resnet34':
        model = torchvision.models.resnet34(pretrained=True)
        model = ME_Resnet34(model, num_classes=num_classes)
        if head_path:
            model.exit_heads.load_state_dict(torch.load(head_path))
        logger.info('Multi-exit Resnet34 is ready.')
        
        transform_train = transforms.Compose([
            transforms.Resize(256),               
            transforms.RandomResizedCrop(224),    
            transforms.RandomHorizontalFlip(),    
            transforms.ToTensor(),                
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        transform_test = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    elif model_name == 'SqueezeNet1_0':
        model = torchvision.models.squeezenet1_0(pretrained=True)
        model = ME_SqueezeNet1_0(
            SqueezeNet=model,
            num_classes=num_classes
        )
        if head_path:
            model.exit_heads.load_state_dict(torch.load(head_path))
        logger.info('Multi-exit SqueezeNet v1.0 is ready.')
            
        transform_train = transforms.Compose([
            transforms.Resize(256),               
            transforms.RandomResizedCrop(224),    
            transforms.RandomHorizontalFlip(),    
            transforms.ToTensor(),                
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        transform_test = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    else:
        raise NotImplementedError
    
    return model, transform_train, transform_test