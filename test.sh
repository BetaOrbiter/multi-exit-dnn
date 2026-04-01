#!/bin/bash

echo "Testing ViT-B/16..."
python test.py --model vit_b16_244 --dataset CIFAR10 --acc_thre 0.95 --regenerate_thre

echo "Testing ResNet34..."
python test.py --model Resnet34 --dataset CIFAR10 --acc_thre 0.6 --regenerate_thre

echo "Testing SqueezeNet1.0..."
python test.py --model SqueezeNet1_0 --dataset CIFAR10 --acc_thre 0.6 --regenerate_thre

echo "Testing InceptionV3..."
python test.py --model InceptionV3 --dataset CIFAR10

echo "Testing InceptionV4..."
python test.py --model InceptionV4 --dataset CIFAR10 --acc_thre 0.6 --regenerate_thre

echo "Testing InceptionResNetV2..."
python test.py --model InceptionResNetV2 --dataset CIFAR10 --acc_thre 0.6 --regenerate_thre

echo "Testing DenseNet121..."
python test.py --model DenseNet121 --dataset CIFAR10

echo "Testing MobileNetV2..."
python test.py --model MobileNetV2 --dataset CIFAR10 --acc_thre 0.55 --regenerate_thre

echo "========================================="
echo "All tests completed!"
echo "Results saved to ./results/"