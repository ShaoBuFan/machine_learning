# 从零手写全连接网络与反向传播：实验报告

**日期**：2026-12-03  
**项目**：`machine_learning` / `src/01_ai_reference`  
**主题**：MNIST 全连接网络、softmax、交叉熵、反向传播、权重可视化  
**实现约束**：核心实验不依赖 PyTorch；参考实现只用 NumPy，教学实现只用 Python 内置数据结构与标准库。

---

## 摘要

本报告记录了在 MNIST 上从零实现两层全连接网络的过程。目标不是追求最高准确率，而是建立一个可运行的“心智模型”：数据以什么形状进入网络、softmax 如何归一化、交叉熵如何产生标量损失、反向传播如何把敏感度一层层传回去、batch 训练如何平均梯度。

我们完成了两个版本：

1. **NumPy 参考实现**：784 → 128（ReLU）→ 10，使用完整 MNIST（60,000/10,000），5 个 epoch，Adam，测试准确率 **97.71%**，梯度检查最大相对误差 **2.47×10⁻⁷**。
2. **纯 Python 教学实现**：784 → 32（ReLU）→ 10，手工 list/循环，无第三方包，使用 2,000/300 子集，5 个 epoch，SGD，测试准确率 **91.67%**，梯度检查最大相对误差 **1.37×10⁻⁸**。

在可视化隐藏层权重时，我们观察到一个明显异常：神经元 18 的 28×28 权重图呈随机噪声。进一步统计发现，它在 2,000 张训练图中只激活了 **2 张（0.1%）**，最大权重仅 0.100，接近初始化上界 0.0875，属于典型的 **dead ReLU（死亡 ReLU）**。该问题已定位，尚未修复，列入下一阶段计划。

---

## 1. 研究目标

今天的目标不是“再跑一个 MNIST 模型”，而是解决一个具体的学习障碍：**概念和微积分都懂，但不知道代码运行时发生了什么。**

具体目标：

1. 不用 `loss.backward()` / `optimizer.step()`，手写全连接层、ReLU、softmax、交叉熵和反向传播。
2. 用数值梯度检查验证手推公式，建立“代码—公式—运行态”的对应关系。
3. 搞清楚模型结构中的命名：`W1/W2`、`b1/b2`、`z1/a1`、`logits/probs` 分别在哪。
4. 把训练后的真实权重画出来，观察网络到底学到了什么。
5. 记录遇到的问题、诊断过程和改进方向。

---

## 2. 实验环境与数据

### 2.1 环境

| 项目 | 配置 |
|---|---|
| 操作系统 | Windows 10.0.26200 x64 |
| Python | 3.13.12（Anaconda） |
| NumPy | 2.5.1（仅参考实现使用） |
| PyTorch | 默认环境未安装，本实验不使用 |
| 纯 Python 实现依赖 | 仅标准库 `math` / `os` / `time` |
| 硬件 | CPU |

### 2.2 数据

- 数据集：MNIST，原始 idx 文件位于 `data/MNIST/raw`。
- 图像：28×28 灰度图，展平成 784 维，像素归一化到 `[0, 1]`。
- 标签：0~9 的整数，不是 one-hot；one-hot 在反向传播里通过 `dlogits[y] -= 1` 隐式体现。
- NumPy 参考实现：60,000 张训练图 / 10,000 张测试图。
- 纯 Python 实现：前 2,000 张训练图 / 前 300 张测试图（为控制 Python 循环耗时）。

---

## 3. 方法与实现

### 3.1 网络结构

NumPy 参考实现：

```
x (784) → Linear(784,128) → ReLU → Linear(128,10) → logits (10)
```

纯 Python 教学实现：

```
x (784) → Linear(784,32) → ReLU → Linear(32,10) → logits (10)
```

参数数量（纯 Python 版）：

| 参数 | 形状 | 数量 |
|---|---:|---:|
| `W1` | 32 × 784 | 25,088 |
| `b1` | 32 | 32 |
| `W2` | 10 × 32 | 320 |
| `b2` | 10 | 10 |
| **合计** | | **25,450** |

### 3.2 前向传播与损失

对单个样本：

$$
z_1 = W_1 x + b_1,\qquad a_1 = \mathrm{ReLU}(z_1)
$$

$$
z_2 = W_2 a_1 + b_2,\qquad p = \mathrm{softmax}(z_2)
$$

$$
L = -\log p_y
$$

softmax 使用减最大值技巧：

$$
p_k = \frac{\exp(z_k - \max_j z_j)}{\sum_j \exp(z_j - \max_j z_j)}
$$

### 3.3 反向传播

$$
\frac{\partial L}{\partial z_2} = p - \mathrm{onehot}(y)
$$

$$
\frac{\partial L}{\partial W_2} = (p - \mathrm{onehot}(y))\,a_1^\top,\qquad
\frac{\partial L}{\partial b_2} = p - \mathrm{onehot}(y)
$$

$$
\frac{\partial L}{\partial a_1} = W_2^\top (p - \mathrm{onehot}(y))
$$

$$
\frac{\partial L}{\partial z_1} = \frac{\partial L}{\partial a_1} \odot \mathbf{1}[z_1 > 0]
$$

$$
\frac{\partial L}{\partial W_1} = \frac{\partial L}{\partial z_1}\,x^\top,\qquad
\frac{\partial L}{\partial b_1} = \frac{\partial L}{\partial z_1}
$$

batch 训练时对 B 个样本的梯度取平均：

$$
\nabla W = \frac{1}{B}\sum_{i=1}^{B}\nabla W_i,\qquad
W \leftarrow W - \eta \nabla W
$$

### 3.4 数值梯度检查

对参数 $\theta$ 使用中心差分：

$$
\frac{\partial L}{\partial \theta}
\approx
\frac{L(\theta + \varepsilon) - L(\theta - \varepsilon)}{2\varepsilon}
$$

相对误差：

$$
\mathrm{rel} = \frac{|g_{\text{numeric}} - g_{\text{analytic}}|}
{\max(10^{-8},\,|g_{\text{numeric}}| + |g_{\text{analytic}}|)}
$$

纯 Python 版对 `W1`、`b1`、`W2`、`b2` 各抽查 5 个元素，共 20 个参数。早期抽查会抽到背景像素或死亡 ReLU 的零梯度，后来改为只抽查解析梯度非零的元素。

### 3.5 训练设置

| 设置 | NumPy 参考实现 | 纯 Python 教学实现 |
|---|---|---|
| 隐藏层宽度 | 128 | 32 |
| 训练/测试样本 | 60,000 / 10,000 | 2,000 / 300 |
| batch size | 64 | 10 |
| 优化器 | Adam, lr=1e-3 | SGD, lr=0.1 |
| epochs | 5 | 5 |
| 初始化 | He | He 均匀 |
| 设备 | CPU | CPU |

---

## 4. 实验结果

### 4.1 总体指标

| 指标 | NumPy 参考实现 | 纯 Python 教学实现 |
|---|---:|---:|
| 测试准确率 | **97.71%** | **91.67%** |
| 最终训练 loss | 0.0555 | 0.1825 |
| 每 epoch 耗时 | ≈1.5 s | ≈8–9 s |
| 梯度检查最大相对误差 | **2.473×10⁻⁷** | **1.374×10⁻⁸** |
| 参数数量 | 101,770 | 25,450 |

纯 Python 版准确率较低是预期内的：训练样本只有 2,000、隐藏层只有 32、优化器是普通 SGD。这不是实现错误；梯度检查通过说明数学翻译是正确的。

### 4.2 纯 Python 训练曲线

```
epoch  1 | loss 0.8354 | test acc 83.00% | 9.1s
epoch  2 | loss 0.3929 | test acc 90.67% | 9.2s
epoch  3 | loss 0.2892 | test acc 89.00% | 8.9s
epoch  4 | loss 0.2263 | test acc 91.33% | 9.2s
epoch  5 | loss 0.1825 | test acc 91.67% | 9.2s
```

第 2 到第 3 个 epoch 测试准确率有回跳（90.67% → 89.00%），与 300 张测试样本的噪声、以及 SGD 的更新幅度有关。

### 4.3 单样本运行态追踪

取测试样本 #11（真值 6）：

| 量 | 值 |
|---|---:|
| `p(6)` | 0.827306 |
| `loss` | 0.189581 |
| `dlogits[6]` | −0.172694 |
| `dlogits[2]`（第二名） | +0.157412 |
| `dW2[6][17]` | −0.512798 |
| `da1[17]` | −0.068630 |
| `dz1[24]` | +0.176146 |
| `dW1[24][325]` | +0.176146 |

batch 平均示例（`W1[24][325]`）：

| 样本 | 真值 | 梯度 |
|---|---:|---:|
| A（#11） | 6 | +0.176146 |
| B（#47） | 2 | −0.061487 |
| 平均 | | +0.057330 |

$$
W_{\text{old}} = 0.069678,\qquad
W_{\text{new}} = 0.069678 - 0.1 \times 0.057330 = 0.063945
$$

这个例子说明：batch 不是“把图拼起来”，而是“逐样本算梯度 → 累加 → 除以 B → 更新”。

### 4.4 隐藏层权重与偏置

对纯 Python 模型（32 个隐藏神经元）统计：

| 统计量 | 值 |
|---|---|
| `b1` 范围 | −0.161 ~ +0.237 |
| 正偏置数量 | 19 |
| 负偏置数量 | 13 |
| 全局最大 `|w|` | 0.357 |
| 样本 #11 激活神经元数 | 19 / 32 |

可视化结果：

- `src/01_ai_reference/assets/hidden_weight_fingerprints.png`：32 个神经元的 28×28 权重指纹。
- `src/01_ai_reference/assets/hidden_layer_connections.svg`：每个神经元最强的一条正权重和一条负权重。
- `src/01_ai_reference/assets/hidden_weight_vs_contribution.png`：静态权重 `W1[i][j]` 与实际贡献 `W1[i][j] × x[j]` 的并排对照。
- `src/01_ai_reference/exports/hidden_layer_summary.csv` / `src/01_ai_reference/exports/hidden_layer_weights.csv`：完整数值导出。

### 4.5 关键发现：神经元 18 是 dead ReLU

权重指纹中，大多数神经元呈现较连贯的色块，而神经元 18 呈随机噪声。统计 2,000 张训练图：

| 神经元 | 激活频率 | `max\|w\|` | `b1` |
|---|---:|---:|---:|
| **18** | **0.10%（2/2000）** | **0.100** | −0.039 |
| 10 | 17.4% | 0.174 | −0.002 |
| 15 | 32.2% | 0.184 | +0.090 |
| 0 | 68.3% | 0.357 | +0.224 |
| 17 | 65.5% | 0.307 | +0.224 |
| 9 | 85.8% | 0.236 | −0.130 |

- 初始化上界：$\sqrt{6/784} \approx 0.0875$。
- 神经元 18 的 `max|w| = 0.100`，非常接近初始化上界，说明它几乎没有被训练。
- 其他神经元激活频率 17%~86%，`max|w|` 0.14~0.36。
- 激活频率与 `max|w|` 的相关系数 `r ≈ 0.59`。

诊断图：`src/01_ai_reference/assets/dead_relu_diagnosis.png`。

**机制：**

$$
dz_{1,i} = da_{1,i}\,\mathbf{1}[z_{1,i} > 0]
$$

如果一个神经元对几乎所有训练样本都输出 `z1 ≤ 0`，ReLU 就把它的梯度恒置为 0；它的 `W1` 行和 `b1[i]` 几乎不再更新，权重停留在随机初始化。再经过“每个神经元按自身最大 |w| 归一化”的权重指纹，随机噪声被拉伸到满色域，看起来就特别凌乱。

**这不是代码 bug，是 ReLU 的已知现象（dead ReLU / dying ReLU）。**

---

## 5. 问题、诊断与处理

| # | 问题 | 证据 | 处理 | 状态 |
|---:|---|---|---|---|
| 1 | 样本 #4238 标签为 7，但视觉上更像 3 | 放大图像后确认 | 图解页面改用更清晰的 #4837 | 已解决 |
| 2 | Pylance 报 `None` 不可下标 | `self.x` / `self.z` 初始化为 `None` | 改为空列表，并在 `backward` 加长度检查 | 已解决 |
| 3 | 网页窄屏横向溢出 | 390px 下 `scrollWidth 666` | grid 子项加 `min-width:0`，图表 `min-width` 调低 | 已解决 |
| 4 | 网页动画在预览环境卡住 | `requestAnimationFrame` 不推进 | 脉冲循环改用 `setTimeout` | 已解决 |
| 5 | 梯度检查抽到大量 0 | 背景像素 / 死亡 ReLU | 只抽查解析梯度非零的元素 | 已解决 |
| 6 | 纯 Python 训练太慢 | 25,450 参数、Python 循环 | 子集 2,000、隐藏层 32 | 已接受 |
| 7 | 神经元 18 权重图呈噪声 | 2/2000 激活，`max|w|≈` 初始化上界 | 诊断为 dead ReLU；计划 LeakyReLU/正偏置初始化 | **待修复** |
| 8 | 命名混乱：`W1/W2` 与“层”、`z2/a2` 与 `logits/probs` | 学习过程中的反复提问 | 增加结构图、层数图、符号对照表 | 已解决 |

---

## 6. 讨论

### 6.1 为什么纯 Python 版只有 91.67%

- 训练样本只有 2,000（参考实现 60,000）。
- 隐藏层只有 32（参考实现 128）。
- 优化器是普通 SGD（参考实现 Adam）。
- 5 个 epoch，没有正则化和学习率调度。

这是刻意的速度—准确率取舍。纯 Python 版的价值是**每一步可见**，不是追平 NumPy 版。

### 6.2 为什么权重可视化有价值

- 它把 `W1[i]` 从 784 个数字变成一张 28×28 的图，可以直接看出神经元是否学到了笔画/局部结构。
- 它暴露了 dead ReLU：如果只看准确率，神经元 18 的问题完全不可见。
- 它把“权重是边的强度”这个抽象概念变成了可观察的模式。

### 6.3 局限

- 纯 Python 版只用了 MNIST 子集，测试准确率有采样噪声（300 张测试图）。
- 没有实现 L2、Dropout、BatchNorm、学习率调度。
- 没有系统比较初始化、优化器、激活函数。
- dead ReLU 只做了诊断，尚未做修复实验。
- 权重指纹做了逐神经元归一化，适合看形状，不适合比较绝对强度。

---

## 7. 当前进度与产出物

### 7.1 代码

| 文件 | 说明 |
|---|---|
| `src/01_ai_reference/numpy/fc_mnist.py` | NumPy 参考实现，784-128-10，Adam，97.71% |
| `src/01_ai_reference/pure/fc_mnist_pure.py` | 纯 Python 实现，784-32-10，SGD，91.67% |
| `src/01_ai_reference/web/fc_mnist_explainer.html` | 交互式图解页面（结构、前向、损失、反向、梯度检查） |

### 7.2 文档

| 文件 | 说明 |
|---|---|
| `src/01_ai_reference/docs/backprop_runtime_model.md` | 运行态心智模型：真实数字、逐层追踪、Q&A |
| `experiment_report_2026-12-03.md` | 本报告 |

### 7.3 图与数据

| 文件 | 说明 |
|---|---|
| `src/01_ai_reference/assets/model_structure.svg` | 前向流水线与符号位置 |
| `src/01_ai_reference/assets/hidden_layer_32.svg` | 32 个隐藏神经元的节点图 |
| `src/01_ai_reference/assets/network_layer_placement.svg` | 层数、ReLU、softmax、交叉熵的位置 |
| `src/01_ai_reference/assets/w1_w2_weights_not_layers.svg` | W1/W2 是权重矩阵，不是层 |
| `src/01_ai_reference/assets/neuron_many_weights.svg` | 一个神经元的 784 条带权入边 |
| `src/01_ai_reference/assets/hidden_layer_connections.svg` | 训练后隐藏层最强入边 + 偏置 |
| `src/01_ai_reference/assets/hidden_weight_fingerprints.png` | 32 个神经元的 28×28 权重指纹 |
| `src/01_ai_reference/assets/hidden_weight_vs_contribution.png` | 权重图 vs 实际贡献图 |
| `src/01_ai_reference/assets/dead_relu_diagnosis.png` | 神经元 18 的 dead ReLU 诊断 |
| `src/01_ai_reference/exports/hidden_layer_summary.csv` | 32 行摘要：偏置、激活、最强正/负权重 |
| `src/01_ai_reference/exports/hidden_layer_weights.csv` | 32×786 完整权重与偏置 |

### 7.4 Git 状态

- 仓库：`D:\CodeProject\AI\machine_learning`
- `src/01_ai_reference/` 目前为 **untracked**，尚未提交。
- 今日未做 commit。

---

## 8. 明天的计划

按优先级：

1. **修复/缓解 dead ReLU（P0）**
   - 实现 LeakyReLU（负半轴斜率 0.01），重新训练，统计激活频率分布。
   - 尝试偏置正初始化（例如 `b = 0.01`）或换随机种子。
   - 对比修复前后：dead 神经元数量、测试准确率、权重指纹。

2. **加 L2 正则（P1）**
   - 在 loss 中加 `λ/2 (||W1||² + ||W2||²)`，反向时 `dW += λW`。
   - 重新跑梯度检查，确认仍然通过。

3. **加第二个隐藏层（P1）**
   - 改为 `784 → 64 → 32 → 10`。
   - 手推第二层 ReLU 的梯度，检查每层形状。
   - 观察多一层是否改善 91.67% 的准确率。

4. **加 momentum / Adam（P2）**
   - 纯 Python 实现 momentum 或 Adam。
   - 与 SGD 对比 3 个 epoch 的 loss 曲线。

5. **整理与提交（P2）**
   - 把 `src/01_ai_reference/` 加入 git，写一个清晰的 commit。
   - 更新仓库 README，链接实验报告和交互页面。

6. **可选：PyTorch 对照**
   - 用 PyTorch 实现同结构模型，对比 logits/梯度。
   - 验证手写实现与自动求导的一致性。

---

## 9. 参考

1. Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). *Learning representations by back-propagating errors.* Nature.
2. LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). *Gradient-based learning applied to document recognition.* Proceedings of the IEEE.
3. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning.* MIT Press, Chapter 6.
4. MNIST 数据集：http://yann.lecun.com/exdb/mnist/

---

## 附录：一句话总结

> 今天把“全连接网络 + softmax + 交叉熵 + 反向传播”从公式手写成了可运行、可验证、可可视化的代码；两个实现都通过了数值梯度检查。最大的意外收获是：准确率之外，权重可视化直接暴露了一个 dead ReLU 神经元，说明“看梯度、看权重”比只看 loss 更能发现问题。
