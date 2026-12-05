# 04_framework_check · 框架对照

用 PyTorch 重新实现同一个网络，**核对**你的手写实现是否正确。

这一层的价值：框架替你算梯度，你只需要比对数值——这是验证手写实现的第二种独立手段（第一种是 `01`/`02` 里的数值梯度检查）。

---

## 文件

| 文件 | 说明 |
|---|---|
| `pytorch_nn.py` | 50 行最小示例，用**假数据**；注释明确映射到你的 `W1/b1/z1/a1` |
| `mnist.py` | 完整 MNIST，784→64→10，Adam，5 epochs |
| `mnist_cnn.py` | CNN 版（LeNet 风格），仓库 README 里记录 99.1% |

### `pytorch_nn.py` 的注释很关键

```python
self.fc1 = nn.Linear(input_size, hidden_size)  # 对应你的 W1, b1
self.fc2 = nn.Linear(hidden_size, output_size) # 对应你的 W2, b2

def forward(self, x):
    x = torch.relu(self.fc1(x))  # 对应你的 z1, a1
    x = self.fc2(x)              # 对应你的 z2（softmax 在 loss 里算）
```

它明确告诉你：`nn.Linear` 就是 `W·x + b`，`nn.CrossEntropyLoss` 内部已经合并了 softmax。

---

## 怎么用这一层核对

### 核对 1：logits 是否一致

同一份权重，同一个输入，你的手写实现和 PyTorch 的 `logits` 应该**完全一致**（误差 < 1e-6）。

做法：

1. 在 PyTorch 里建模型，把 `W1/b1/W2/b2` 用 `torch.tensor(...)` 手动塞进去（**不要**用它的随机初始化）。
2. 用同一张图跑 `model(x)`，拿到 `logits`。
3. 用你的手写实现跑同一张图。
4. 比对两个 10 维向量。

### 核对 2：梯度是否一致

`loss.backward()` 之后，`model.fc1.weight.grad` 就是 `dW1`，`model.fc1.bias.grad` 就是 `db1`。

- `nn.Linear` 的 `weight` 形状是 `(out, in)`——和你的 `W1` (32, 784) 一致 ✓
- 所以可以直接逐元素比对，不用转置

### 核对 3：为什么框架版准确率更高

`mnist.py` 用隐藏层 64 + Adam + 完整 MNIST；你的手写版用隐藏层 32 + SGD + 2,000 张子集。  
差距来自配置，不是实现错误（梯度检查都通过了）。

---

## 关键认知

| 手写 | PyTorch |
|---|---|
| `z = W·x + b` | `nn.Linear` |
| `a = max(0, z)` | `torch.relu` |
| `softmax` + `cross_entropy` | `nn.CrossEntropyLoss`（内部合并） |
| `dZ2 = p − onehot(y)` | `loss.backward()` 自动算 |
| `W ← W − lr·dW` | `optimizer.step()` |

**框架没有魔法，它做的就是你手写的这些。**

---

## 运行

```bash
# 从仓库根目录
python src/04_framework_check/pytorch_nn.py
python src/04_framework_check/mnist.py
python src/04_framework_check/mnist_cnn.py
```

数据路径已经改成基于 `__file__`，指向仓库根的 `data/MNIST/raw`，不依赖当前工作目录。

---

## AI 在这个板块的权限

| AI 可以做 | AI 不可以做 |
|---|---|
| 解释框架内部行为 | 替你写手写版 |
| 帮你写「塞权重进 PyTorch」的对照脚本 | 替你做完整的梯度比对 |
| 解释数值差异的来源 | 直接说「你这里错了」而不给推理 |

---

## 做完之后

回到 `90_retro/recite.md`，补上第 5 部分「诊断」里关于框架对照的内容。
