# Poster 内容整理指南

本文件用于帮助小组成员整理课程最终 poster 内容。  
Poster 重点展示：**我们复现了什么、为什么这样复现、实验结果说明了什么、模型在哪些条件下会失败或受限。**

本指南不对美术风格、配色、排版做强制要求。

---

## 1. Poster 总主题

建议标题：

```text
机器学习论文复现：ResNet、Vision Transformer 与 ConvNeXt V2
```

建议主线：

```text
从深层 CNN、纯 Transformer 到现代 ConvNet：三类视觉模型的复现与比较
```

三篇论文可以形成一条清晰的视觉模型发展线索：

| 论文 | 代表路线 | 核心问题 |
|---|---|---|
| ResNet | 深层 CNN | 深层 plain CNN 为什么会退化？ |
| Vision Transformer | 纯 Transformer | 图像能否像文本一样被 token 化并输入 Transformer？ |
| ConvNeXt V2 | 现代 ConvNet + 自监督 | ConvNet 如何结合 masked autoencoder 自监督学习？ |

---

## 2. Poster 建议结构

建议包含以下 7 个部分：

1. 项目背景与选题动机
2. 三篇论文方法概览
3. 实验设置
4. 复现结果
5. 消融实验
6. Failure Analysis
7. 总结与小组分工

---

## 3. 项目背景与选题动机

这一部分回答：

- 为什么选择这三篇论文？
- 它们分别代表计算机视觉模型发展的哪条路线？
- 复现这些论文想验证什么？

可以写：

```text
本项目围绕计算机视觉模型的发展路径，选择 ResNet、Vision Transformer 和 ConvNeXt V2 三篇代表性论文进行复现。三者分别代表深层 CNN、纯 Transformer 图像建模和现代 ConvNet 自监督学习三条路线。我们通过主实验、消融实验和 failure analysis，验证论文核心结论是否能在课程规模实验中得到支持。
```

---

## 4. 三篇论文方法概览

建议用一张表展示三篇论文的核心思想：

| 论文 | 核心方法 | 一句话解释 |
|---|---|---|
| ResNet | Residual Connection | 通过 shortcut 学习残差，缓解深层网络优化退化 |
| Vision Transformer | Image Patches as Tokens | 将图像切成 patch，把 patch 当作 token 输入 Transformer |
| ConvNeXt V2 | FCMAE + GRN | 将现代 ConvNet 与 masked autoencoder 自监督学习共同设计 |

---

## 5. 各子项目展示内容

### 5.1 ResNet

ResNet 是目前实验结果最完整的部分，建议作为 poster 中主要结果之一。

建议展示：

- PlainNet-18 / PlainNet-34 / ResNet-18 / ResNet-34 主实验表；
- validation accuracy 曲线；
- shortcut 消融结果；
- small-data failure analysis。

可放核心结果：

| Model | Best Val Acc (%) |
|---|---:|
| PlainNet-18 | 94.12 |
| PlainNet-34 | 92.06 |
| ResNet-18 | 94.30 |
| ResNet-34 | 94.40 |

可写结论：

```text
PlainNet-34 相比 PlainNet-18 出现性能下降，而 ResNet-34 没有出现同样退化，并且明显优于 PlainNet-34。该结果支持 ResNet 论文中 residual connection 缓解深层网络优化退化的核心结论。
```

shortcut 消融可放：

| Model | Best Val Acc (%) |
|---|---:|
| ResNet-34 | 94.40 |
| ResNet-34 no shortcut | 91.84 |

结论：

```text
移除 shortcut 后，ResNet-34 性能明显下降，说明 residual shortcut 是性能提升的关键因素。
```

---

### 5.2 Vision Transformer

ViT 部分建议重点展示：图像如何被转换为 Transformer 可以处理的 token 序列，以及小数据场景下 ViT 的局限。

建议展示：

- patch embedding 示意；
- class token + position embedding；
- SimpleViT 与 CNN baseline 的对比结果；
- patch size、depth、embedding dimension、position embedding 等消融结果。

根据当前 ViT 项目结果，可以放入以下核心表：

| Experiment | Best Acc (%) | 说明 |
|---|---:|---|
| CIFAR-10 ResNet18 | 92.32 | CNN baseline |
| CIFAR-10 SimpleCNN | 88.14 | 简单 CNN baseline |
| CIFAR-10 ViT patch4 | 77.46 | 主 ViT 复现 |
| CIFAR-10 ViT patch8 | 71.38 | patch size 消融 |
| ViT no position embedding | 70.28 | position embedding 消融 |
| ViT mean pooling | 79.40 | pooling 策略消融 |
| ViT depth8 patch4 | 79.34 | depth 消融 |

可写结论：

```text
课程规模实验中，SimpleViT 能够跑通图像 patch token 化与 Transformer encoder 分类流程，但从零训练时明显低于 CNN baseline。这与 ViT 论文结论一致：ViT 缺少 CNN 的局部性和平移等变等视觉归纳偏置，因此更依赖大规模预训练和强正则化。
```

---

### 5.3 ConvNeXt V2

ConvNeXt V2 部分建议展示：现代 ConvNet 如何与 masked autoencoder 自监督学习共同设计，以及 GRN 如何缓解 feature collapse。

建议展示：

- ConvNeXt V1 block vs ConvNeXt V2 block；
- GRN 的作用；
- V1 / V2 / 改进模型的训练结果；
- 鲁棒性或 failure analysis 结果。

根据当前 notebook 运行结果，可以放入以下核心表：

| Model | Final Test Acc (%) | 说明 |
|---|---:|---|
| ConvNeXt V1 Baseline | 84.83 | baseline |
| ConvNeXt V2 Replicated GRN | 84.77 | 复现 GRN |
| SAGRN Improved | 84.98 | 小组改进版本 |

鲁棒性压力测试结果：

| Model | Noise Acc (%) | Downsample Acc (%) | Cutout Acc (%) |
|---|---:|---:|---:|
| ConvNeXt V1 Baseline | 32.42 | 34.89 | 29.65 |
| ConvNeXt V2 Replicated | 52.97 | 47.89 | 49.92 |
| SAGRN Improved | 64.90 | 59.84 | 55.60 |

可写结论：

```text
ConvNeXt V2 的核心思想是将模型结构和自监督学习框架共同设计。GRN 通过增强通道间竞争缓解 feature collapse，使 ConvNet 在 masked image modeling 场景下获得更好的表示能力。当前 notebook 结果显示，改进模型在干净测试集上略有提升，并且在噪声、下采样和遮挡条件下表现出更强鲁棒性。
```

---

## 6. 消融实验展示建议

Poster 中不需要展示所有消融，只选择最能支撑结论的即可。

建议放三类消融：

| 子项目 | 推荐消融 | 展示目的 |
|---|---|---|
| ResNet | no shortcut | 证明 shortcut 是关键 |
| ViT | patch size / no position embedding / mean pooling | 证明 patch、位置编码和 pooling 策略影响 ViT 表现 |
| ConvNeXt V2 | GRN / improved version | 证明通道竞争和归一化设计影响表示学习 |

---

## 7. Failure Analysis 展示建议

Poster 中建议至少展示一个明确 failure case。  
目前最适合展示的是 ResNet small-data failure case。

| Setting | Best Val Acc (%) | Final Train Acc (%) | Final Val Acc (%) |
|---|---:|---:|---:|
| ResNet-34 full data | 94.40 | 99.98 | 94.40 |
| ResNet-34 small data | 66.38 | 98.69 | 65.34 |

可写结论：

```text
ResNet-34 在小数据场景下可以很好拟合训练集，但验证准确率显著下降，说明失败原因主要是 overfitting / data scarcity，而不是 optimization issue。Residual connection 主要解决深层网络优化问题，不能自动解决数据不足导致的泛化问题。
```

也可以补充 ViT 的 failure 角度：

```text
ViT 从零训练时低于 CNN baseline，说明在小数据或课程规模实验中，缺少 CNN 归纳偏置会导致泛化不足。
```

ConvNeXt V2 的 failure 角度：

```text
ConvNeXt V1 在噪声、下采样、遮挡条件下准确率大幅下降，说明通道特征冗余和 feature collapse 会削弱模型鲁棒性。
```

---