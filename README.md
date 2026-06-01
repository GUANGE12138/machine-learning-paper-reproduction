# 机器学习论文复现

本仓库用于课程项目 **机器学习论文复现** 的统一管理。项目以小组为单位，分别整理和复现三篇计算机视觉方向的代表性论文，并对比不同模型设计思路、实验结论和失败边界。

本仓库包含三个子项目：

1. ResNet：Deep Residual Learning for Image Recognition
2. ConvNeXt V2：Co-designing and Scaling ConvNets with Masked Autoencoders
3. Vision Transformer：An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale

---

## 1. 项目目标

本项目不是单纯追求模型准确率，而是围绕论文核心问题进行复现和分析：

- 理解论文提出的问题和动机；
- 复现核心模型或关键实验；
- 对比 baseline 与 paper method；
- 完成必要的 ablation study；
- 分析模型在什么条件下会失败；
- 总结不同视觉模型路线之间的联系与区别；
- 为最终 poster 展示提供代码、结果和报告材料。

---

## 2. 仓库结构

```text
machine-learning-paper-reproduction/
├── README.md
├── POSTER_GUIDE.md
├── .gitignore
├── resnet/
├── ConvNeXt V2/
└── vision transformer/
```

各目录说明：

| 路径 | 内容 |
|---|---|
| `resnet/` | ResNet 论文复现，包括代码、配置、实验结果、报告 |
| `ConvNeXt V2/` | ConvNeXt V2 论文材料，包括论文、notebook 和实验整理 |
| `vision transformer/` | Vision Transformer 论文复现，包括代码、配置、报告和实验结果 |
| `POSTER_GUIDE.md` | 小组 poster 内容整理指南 |
| `.gitignore` | 数据、模型权重、缓存文件的忽略规则 |

---

## 3. 子项目说明

### 3.1 ResNet

论文：**Deep Residual Learning for Image Recognition**

核心问题：深层 plain CNN 继续加深后可能出现 degradation problem，即训练误差和验证误差同时变差。

复现重点：

- PlainNet-18 vs PlainNet-34；
- ResNet-18 vs ResNet-34；
- PlainNet-34 vs ResNet-34；
- shortcut 消融；
- optimizer / scheduler 消融；
- small-data failure analysis。

当前状态：

- 主实验已完成；
- shortcut 消融已完成；
- small-data failure analysis 已完成；
- 完整复现报告已完成。

---

### 3.2 ConvNeXt V2

论文：**ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders**

核心问题：现代 ConvNet 是否可以与 masked autoencoder 自监督学习共同设计，从而提升表示学习能力。

论文关键点：

- 提出 Fully Convolutional Masked Autoencoder；
- 使用 sparse convolution 或 masked dense convolution 处理可见区域；
- 提出 Global Response Normalization，用于缓解 feature collapse；
- 说明 ConvNeXt V2 + FCMAE 可以提升 ConvNet 的表示学习能力。

当前材料：

- ConvNeXt V2 论文 PDF；
- 复现 notebook；
- 后续可补充实验结果、分析报告和可视化图表。

---

### 3.3 Vision Transformer

论文：**An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale**

核心问题：能否在不依赖 CNN 的情况下，直接将 Transformer 用于图像分类。

论文关键点：

- 将图像切分为固定大小 patch；
- 将 patch 当作 token 输入 Transformer Encoder；
- 使用 class token 做分类；
- 使用 position embedding 保留位置信息；
- 强调 ViT 在大规模预训练下表现更强，但小数据场景下更依赖数据规模和正则化。

当前状态：

- 已有独立代码仓库或项目来源；
- 代码来源参考：https://github.com/001-s001/MLProject_viT
- 后续需要整合关键实验结果、报告和 poster 内容。

---

## 4. 当前仓库用途

本仓库用于统一保存小组论文复现材料，便于：

- 成员之间共享代码和结果；
- 汇总实验记录；
- 管理最终报告和 poster 素材；
- 展示每个成员的贡献；
- 作为课程项目提交材料的一部分。

---

## 5. 小组提交说明

每个子项目建议至少包含：

- 论文 PDF 或论文链接；
- 代码或 notebook；
- 实验配置；
- 关键实验结果；
- 简要复现报告或结果说明；
- 可用于 poster 的图表和结论。

如果某个子项目尚未完全复现实验，应在对应 README 或报告中明确说明当前完成内容和后续扩展方向。
