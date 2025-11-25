## TODO

* [ ] 四个模型
  * [x] SqueezeNet v1.0
  * [ ] ResNet-34
  * [x] ViT
  * [ ] VGG-16
* [ ] 数据集
  * [x] cifar-10
  * [ ] cifar-100
* [ ] 测试功能
  * [ ] 每层和出口FLOPs统计
  * [ ] 主干网络中间数据大小
  * [x] 各提前出口退出率
  * [x] 置信度阈值（要求正确率大于等于80%）


## TO 小诚诚

### 怎么使用

训练网络：
```bash
python train.py --model vit_b16_244 --dataset CIFAR10
```

测试网络：
```bash
python test.py --model vit_b16_244 --dataset CIFAR10 --regenerate_thre
```

权重文件会自动保存到 `./weights/{dataset}/{model}/` 目录下。

其它参数见代码