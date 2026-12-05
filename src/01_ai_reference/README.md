# From Scratch：MNIST 全连接网络

这个目录把“从零手写反向传播”的代码、文档、图和导出数据分开存放，避免所有文件堆在一起。

> 环境（必须使用 `ml` conda 环境）、研究风格、出图规范见仓库根目录的 [AGENTS.md](../../AGENTS.md)。

## 目录结构

```
src/01_ai_reference/
├── README.md                     ← 你在这里
├── pure/
│   └── fc_mnist_pure.py          # 纯 Python 实现（无第三方包）
├── numpy/
│   └── fc_mnist.py               # NumPy 参考实现
├── web/
│   └── fc_mnist_explainer.html   # 交互式图解页面
├── docs/
│   ├── backprop_runtime_model.md # 反向传播运行态心智模型
│   └── experiment_report_2026-12-03.md
├── assets/                       # 结构图、权重图、诊断图
└── exports/                      # 训练后导出的 CSV
```

## 快速开始

### 纯 Python 版（推荐从这里读）

不依赖 NumPy / PyTorch，只用 Python 标准库。

```bash
python src/01_ai_reference/pure/fc_mnist_pure.py
```

- 结构：784 → 32（ReLU）→ 10
- 训练：2,000 张图，5 个 epoch
- 测试准确率：91.67%
- 耗时：约 45 秒（CPU）
- 嫌慢：把文件顶部的 `TRAIN_SIZE` 改成 500、`EPOCHS` 改成 2

### NumPy 版

```bash
python src/01_ai_reference/numpy/fc_mnist.py
python src/01_ai_reference/numpy/fc_mnist.py --gradcheck-only
python src/01_ai_reference/numpy/fc_mnist.py --optimizer sgd --lr 0.1 --epochs 3
```

- 结构：784 → 128（ReLU）→ 10
- 训练：完整 MNIST（60,000 / 10,000）
- 测试准确率：97.71%
- 需要安装 NumPy

### 交互式图解

直接用浏览器打开：

```
src/01_ai_reference/web/fc_mnist_explainer.html
```

页面是自包含的，不依赖外部 CDN；包含结构图、前向、softmax/交叉熵、反向传播、梯度检查和训练曲线。

## 阅读顺序

1. `docs/backprop_runtime_model.md`：先用真实样本建立运行态心智模型。
2. `pure/fc_mnist_pure.py`：逐行看纯 Python 实现。
3. `docs/experiment_report_2026-12-03.md`：今天的实验记录、问题与下一步计划。
4. `web/fc_mnist_explainer.html`：用图再复习一遍。

## 产出物

| 文件 | 说明 |
|---|---|
| `pure/fc_mnist_pure.py` | 纯 Python 全连接网络、softmax、交叉熵、反向传播、梯度检查 |
| `numpy/fc_mnist.py` | NumPy 参考实现，支持 SGD / Adam |
| `web/fc_mnist_explainer.html` | 交互式图解页面 |
| `docs/backprop_runtime_model.md` | 运行态心智模型：形状、缓存、梯度、batch |
| `docs/experiment_report_2026-12-03.md` | 实验报告：目标、方法、结果、问题、计划 |
| `assets/model_structure.svg` | 前向流水线与符号位置 |
| `assets/hidden_layer_32.svg` | 32 个隐藏神经元的节点图 |
| `assets/network_layer_placement.svg` | 层数、ReLU、softmax、交叉熵的位置 |
| `assets/w1_w2_weights_not_layers.svg` | W1/W2 是权重矩阵，不是层 |
| `assets/neuron_many_weights.svg` | 一个神经元的 784 条带权入边 |
| `assets/hidden_layer_connections.svg` | 训练后隐藏层最强入边 + 偏置 |
| `assets/hidden_weight_fingerprints.png` | 32 个神经元的 28×28 权重指纹 |
| `assets/hidden_weight_vs_contribution.png` | 权重图 vs 实际贡献图 |
| `assets/dead_relu_diagnosis.png` | 神经元 18 的 dead ReLU 诊断 |
| `exports/hidden_layer_summary.csv` | 32 行摘要：偏置、激活、最强正/负权重 |
| `exports/hidden_layer_weights.csv` | 32×786 完整权重与偏置 |

## 数据

- MNIST 原始 idx 文件：仓库根目录的 `data/MNIST/raw`。
- 纯 Python 版只读取前 2,000 张训练图和前 300 张测试图。
- NumPy 版读取完整 MNIST。
- 两个实现都使用 `Path(__file__)` 定位数据，不依赖当前工作目录。

## 备注

- `pure/fc_mnist_pure.py` 刻意保持单文件、自包含，方便从头到尾读完；没有拆成多个模块。
- `assets/` 里的图由训练后的真实权重生成，不是示意图。
- `exports/` 里的 CSV 对应纯 Python 模型的一次训练结果（seed=0）。
