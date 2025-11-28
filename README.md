## TODO

* [ ] 九个模型
  * [x] SqueezeNet v1.0
  * [x] ResNet-34
  * [x] ViT
  * [x] Inception v3
  * [x] Inception v4
  * [x] MobileNet v2
  * [x] Inception-ResNet v2
  * [x] DenseNet-121
  * [ ] VGG-16
* [ ] 数据集
  * [x] cifar-10
  * [x] cifar-100
* [x] 测试功能
  * [x] 运行时性能统计
  * [x] 主干网络中间数据大小
  * [x] 各提前出口退出率
  * [x] 置信度阈值（要求正确率大于等于80%）


## TO 小诚诚

### 怎么使用

训练网络：
```bash
# CIFAR-10 (自动下载)
python train.py --model vit_b16_244 --dataset CIFAR10

# CIFAR-100 (自动下载)
python train.py --model InceptionV3 --dataset CIFAR100
```

测试网络：
```bash
python test.py --model vit_b16_244 --dataset CIFAR10 --regenerate_thre
```

运行时性能统计：
```bash
# 使用默认参数
python test.py --model Resnet34 --dataset CIFAR10

# 自定义 profiling 参数
python test.py --model vit_b16_244 --dataset CIFAR10 \
    --batch_size 32 \
    --profile_warmup 20 \
    --profile_iterations 200
```

权重文件会自动保存到 `./weights/{dataset}/{model}/` 目录下。

其它参数见代码