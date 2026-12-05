# 05_projects · 独立小项目

这里放**不为了学概念、而是为了做一个能跑的东西**的代码。

---

## numberOCR · 手写数字识别（纯 Python）

**这是本仓库最早的纯 Python 手写反向传播实现**，比 `01_ai_reference/pure/fc_mnist_pure.py` 还早。  
它一直被当成「项目」，但其实是最值得反刍的手写范本。

### 文件

| 文件 | 行数 | 内容 |
|---|---:|---|
| `utils.py` | 160 | softmax / cross_entropy / relu / init_model / forward / **backward** / update / predict / train |
| `processFiles.py` | 65 | 解析 BMP，转灰度数组 |
| `numberOCR.py` | 33 | 主脚本 |
| `data/0~3/` | — | 4 个类别，每类 3 张训练图 |
| `test/` | — | 4 张测试图 |

### 和 01 纯 Python 版的区别

| | numberOCR | 01 pure 版 |
|---|---|---|
| 数据 | 12 张自制 BMP | MNIST 2,000 张 |
| 隐藏层 | 64 | 32 |
| 反向传播 | 手写 | 手写 |
| 梯度检查 | ❌ 没有 | ✅ 有 |
| batch | ❌ 逐样本 | ✅ batch=10 |
| 参数传递 | 裸变量（`W1, b1, W2, b2`） | `Linear` / `MLP` 类 |

**它没有梯度检查，所以无法证明自己的反向传播是对的**——这正是后来写 `01` 纯 Python 版时补上的东西。

### 已知问题（留给反刍）

读代码时发现的 bug，**不要直接改，先自己判断对不对**：

#### 问题 1：`random.shuffle` 的位置

```python
def train(dataset, W1, b1, W2, b2, epochs=50, lr=0.01):
    for epoch in range(epochs):
        total_loss = 0
        for x, y in dataset:
            random.shuffle(dataset)   # ← 在「每个样本」循环里
            z1, a1, probs = forward(x, W1, b1, W2, b2)
```

- `shuffle` 应该在**每个 epoch 开头**调一次
- 现在每处理一个样本就重排整个数据集，等于每 epoch 排 N 次
- 而且它在**迭代过程中修改正在遍历的 list**

**练习**：这会破坏训练正确性吗？还是只是浪费时间和让 loss 曲线变噪声？

#### 问题 2：`total_loss` 累加了但从未使用

训练过程完全不可见——你不知道 loss 在降还是在震荡。

#### 问题 3：`forward` / `backward` 用裸变量传递

```python
def forward(x, W1, b1, W2, b2):        # 5 个参数
def backward(x, z1, a1, probs, y, W2): # 6 个参数
def update(W1, b1, W2, b2, dW1, db1, dW2, db2, lr):  # 9 个参数
```

这就是为什么后来要抽象出 `Linear` 类——缓存 `self.x` 让 `backward` 只需要 `dz` 一个参数。

### 运行

**必须从仓库根目录运行**（`data_root` 是相对路径）：

```bash
python src/05_projects/numberOCR/numberOCR.py
```

预期输出：训练集 12 张全部预测正确，测试图 `2_0.bmp` 预测为 2（概率约 0.77–0.79，随机初始化每次略有不同）。

### 反刍任务

1. 给 `numberOCR` 加一个**梯度检查**（参考 `01_ai_reference/pure/fc_mnist_pure.py` 的 `gradient_check`）。它的反向传播对不对？
2. 把 `shuffle` 挪到正确位置，看准确率和训练时间有没有变化。
3. 把它重构成 `Linear` / `ReLU` / `MLP` 三个类，体会「缓存 `self.x`」带来的简化。

---

## AI 在这个板块的权限

| AI 可以做 | AI 不可以做 |
|---|---|
| review、提改进建议 | **重写整个项目** |
| 解释某个函数在做什么 | 替你修 bug |
| 提示「这里可能有问题」 | 直接给出修复后的代码 |

**这个板块的 bug 是刻意留给你的学习材料**，别让 AI 修掉。
