from .ME_SqueezeNet1_0 import ME_SqueezeNet1_0
from .ME_ViT_B16_224 import ME_ViT_B16_224
from .ME_Resnet34 import ME_Resnet34
from .ME_InceptionV4 import ME_InceptionV4
from .ME_InceptionV3 import ME_InceptionV3
from .ME_InceptionResNetV2 import ME_InceptionResNetV2
from .ME_DenseNet import ME_DenseNet
from .ME_MobileNetV1 import ME_MobileNetV2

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
            squeezenet_model=model,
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
        
    elif model_name == 'InceptionV3':
        # 兼容新版torchvision，使用 weights 并强制 aux_logits=True
        from torchvision.models import Inception_V3_Weights
        model = torchvision.models.inception_v3(weights=Inception_V3_Weights.DEFAULT, aux_logits=True)
        # 如果不需要辅助分类头，可以直接丢弃
        model.AuxLogits = None
        model = ME_InceptionV3(model, num_classes=num_classes)
        if head_path:
            model.exit_heads.load_state_dict(torch.load(head_path))
        logger.info('Multi-exit InceptionV3 is ready.')
        
        transform_train = transforms.Compose([
            transforms.Resize(320),               
            transforms.RandomResizedCrop(299),    
            transforms.RandomHorizontalFlip(),    
            transforms.ToTensor(),                
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        transform_test = transforms.Compose([
            transforms.Resize(320),
            transforms.CenterCrop(299),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
    elif model_name == 'InceptionV4':
        model = timm.create_model('inception_v4', pretrained=True)
        model = ME_InceptionV4(model, num_classes=num_classes)
        if head_path:
            model.exit_heads.load_state_dict(torch.load(head_path))
        logger.info('Multi-exit InceptionV4 is ready.')
        
        transform_train = transforms.Compose([
            transforms.Resize(320),               
            transforms.RandomResizedCrop(299),    
            transforms.RandomHorizontalFlip(),    
            transforms.ToTensor(),                
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        transform_test = transforms.Compose([
            transforms.Resize(320),
            transforms.CenterCrop(299),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
    elif model_name == 'InceptionResNetV2':
        model = timm.create_model('inception_resnet_v2', pretrained=True)
        model = ME_InceptionResNetV2(model, num_classes=num_classes)
        if head_path:
            model.exit_heads.load_state_dict(torch.load(head_path))
        logger.info('Multi-exit InceptionResNetV2 is ready.')
        
        transform_train = transforms.Compose([
            transforms.Resize(320),               
            transforms.RandomResizedCrop(299),    
            transforms.RandomHorizontalFlip(),    
            transforms.ToTensor(),                
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        transform_test = transforms.Compose([
            transforms.Resize(320),
            transforms.CenterCrop(299),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
    elif model_name == 'DenseNet121':
        model = timm.create_model('densenet121', pretrained=True)
        model = ME_DenseNet(model, num_classes=num_classes)
        if head_path:
            model.exit_heads.load_state_dict(torch.load(head_path))
        logger.info('Multi-exit DenseNet121 is ready.')
        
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
        
    elif model_name == 'MobileNetV2':
        model = torchvision.models.mobilenet_v2(pretrained=True)
        model = ME_MobileNetV2(model, num_classes=num_classes)
        if head_path:
            model.exit_heads.load_state_dict(torch.load(head_path))
        logger.info('Multi-exit MobileNetV2 is ready.')
        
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
        raise NotImplementedError(f"Model {model_name} is not supported. "
            f"Available models: vit_b16_244, Resnet34, SqueezeNet1_0, InceptionV3, "
            f"InceptionV4, InceptionResNetV2, DenseNet121, MobileNetV2")
    
    return model, transform_train, transform_test