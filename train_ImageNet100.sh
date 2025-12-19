#!/bin/bash
# epochs都是默认值50，batch_size都是默认值128
echo "Training ViT-B/16..."
python train.py --model vit_b16_244 --dataset ImageNet100 --batch_size 64 --lr 0.005 --num_epochs 20 --step_size 5 --gamma 0.6

echo "Training ResNet34..."
python train.py --model Resnet34 --dataset ImageNet100 --batch_size 64 --lr 0.005 --num_epochs 20 --step_size 5 --gamma 0.6

echo "Training SqueezeNet1.0..."
python train.py --model SqueezeNet1_0 --dataset ImageNet100 --batch_size 64 --lr 0.005 --num_epochs 20 --step_size 5 --gamma 0.6

echo "Training InceptionV3..."
python train.py --model InceptionV3 --dataset ImageNet100 --batch_size 64 --lr 0.005 --num_epochs 20 --step_size 5 --gamma 0.6

echo "Training InceptionV4..."
python train.py --model InceptionV4 --dataset ImageNet100 --batch_size 64 --lr 0.005 --num_epochs 20 --step_size 5 --gamma 0.6

echo "Training InceptionResNetV2..."
python train.py --model InceptionResNetV2 --dataset ImageNet100 --batch_size 64 --lr 0.005 --num_epochs 20 --step_size 5 --gamma 0.6

#从这往上都训练完了，但我不确定epochs和batch_size对不对
echo "Training DenseNet121..."
python train.py --model DenseNet121 --dataset ImageNet100 --batch_size 64 --lr 0.005 --num_epochs 20 --step_size 5 --gamma 0.6

echo "Training MobileNetV2..."
python train.py --model MobileNetV2 --dataset ImageNet100 --batch_size 64 --lr 0.005 --num_epochs 20 --step_size 5 --gamma 0.6

echo "========================================="
echo "All trainning completed!"