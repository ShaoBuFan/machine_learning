# 03_handwritten · 手写版任务卡

对应学习理论：Use-Modify-Create 的 **Create** 层。  
也对应 **generation effect**——自己生成的内容比读到的记得牢。

---

## 硬规则

> **不许打开 `01_ai_reference/` 的任何代码。**

这是唯一的硬规则。文档可以查（`backprop_runtime_model.md`），代码不行。

理由：一旦看了完整实现，这一层就退化成「抄写」，generation effect 全部失效。

---

## 任务

从零写出一个全连接网络，在 MNIST 上训练到 **≈91.67%**。

结构：

```
x (784) → Linear(784,32) → ReLU → Linear(32,10) → logits (10)
```

要求：

1. **不用 NumPy / PyTorch**，只用 Python 标准库。
2. 向量用 `list`，矩阵用 `list[list]`，所有乘加写成循环。
3. 自己实现：softmax、交叉熵、ReLU、前向、反向、SGD。
4. 自己做数值梯度检查，验证反向传播是对的。
5. 训练 5 个 epoch，测试准确率接近 91.67%。

建议文件名：`fc_mnist.py`

---

## 允许查的东西

| 可以查 | 不可以查 |
|---|---|
| `01_ai_reference/docs/backprop_runtime_model.md` | `01_ai_reference/pure/fc_mnist_pure.py` |
| `01_ai_reference/docs/experiment_report_*.md` | `01_ai_reference/numpy/fc_mnist.py` |
| 自己的笔记、`90_retro/` | `01_ai_reference/web/*.html` 里的代码 |
| 官方文档（Python 标准库） | `02_guided/fc_mnist_guided.py` |
| 论文 / 教材 | `04_framework_check/` |

---

## 建议的推进顺序

### 第 1 步：先写「预测」

打开任何文件之前，在 `90_retro/recite.md` 里写下：

- `z1`、`a1`、`logits`、`probs` 各是什么形状
- `dW2[k][j]` 等于哪两个数相乘
- `da1[j]` 为什么要对 10 个输出求和
- `dz1[i]` 的开关条件是什么

写不出来的回去查文档（不是查代码）。

### 第 2 步：先写前向，跑出 loss

- 读 MNIST（`data/MNIST/raw` 的 idx 格式）
- `Linear.forward`：`z = W·x + b`
- `ReLU.forward`：`max(0, v)`
- `softmax`：记得减最大值
- `cross_entropy`：`−log p[y]`

跑通后应该能看到 loss 在 2.3 左右（随机初始化，10 分类）。

### 第 3 步：写反向，用梯度检查验收

- `dZ2 = p − onehot(y)`
- `dW2 = dZ2 · a1ᵀ`（外积）
- `da1 = W2ᵀ · dZ2`
- `dz1 = da1 * (z1 > 0)`
- `dW1 = dz1 · xᵀ`

**梯度检查必须通过（最大相对误差 < 1e-6）**，不通过不要往下走。

### 第 4 步：写 SGD，跑训练

- `W ← W − lr·dW`
- batch 梯度要**累加**，最后除以 batch 大小
- 5 个 epoch 后应该 ≈ 91.67%

---

## 自测清单

做完之后逐条打勾。做不到的回去补。

### 结构
- [ ] 我能说出 `W1[i][j]` 是哪条边
- [ ] 我能说出 `layers[0]` / `layers[1]` / `layers[2]` 各是什么
- [ ] 我知道 ReLU 为什么不算一层
- [ ] 我知道输出层后面为什么没有 ReLU

### 前向
- [ ] 我能写出 softmax 减最大值的理由
- [ ] 我知道 `cross_entropy` 为什么只看正确类别
- [ ] 我知道 `logits` 和 `probs` 的区别

### 反向
- [ ] 我能推导 `dZ2 = p − onehot(y)`
- [ ] 我能解释 `dW2 = dZ2 · a1ᵀ` 的形状是怎么对上的
- [ ] 我能解释 `da1` 为什么要求和
- [ ] 我知道 ReLU 反向的开关条件用 `z1` 而不是 `a1`
- [ ] 我知道为什么 `gradW` 用 `+=` 不用 `=`

### 训练
- [ ] 我能解释 batch 的「平均」在代码里怎么发生
- [ ] 我知道 `lr / len(batch)` 在做什么
- [ ] 我知道梯度检查为什么要挑非零梯度

### 诊断
- [ ] 我知道 dead ReLU 是什么、怎么发现的
- [ ] 我能说出本仓库里哪个神经元是 dead ReLU

---

## AI 在这个板块的权限

| AI 可以做 | AI 不可以做 |
|---|---|
| review 你的代码，指出 bug | **写代码** |
| 苏格拉底式反问（"你觉得 dW2 的形状应该是？"） | **给完整函数** |
| 出题考你 | 直接说答案 |
| 解释报错信息 | 替你跑通 |
| 建议下一步读什么 | 打开 01 的代码给你看 |

### 合格的对话长什么样

**你**：我这个 `dW2` 算出来形状不对。

**AI**：先确认一下：`a1` 的长度是多少？`dZ2` 的长度是多少？`W2` 你希望是什么形状？——把这三个数说出来，我们再看是哪一步对不上。

**不合格的回答**：

**AI**：你应该写 `dW2 = [[dlogits[i] * a1[j] for j in range(32)] for i in range(10)]`。

---

## 遇到死胡同

如果卡了超过 30 分钟：

1. 回到 `02_guided`，把那 7 处重新填一遍（不看 01）。
2. 仍然卡住，才允许打开 `01_ai_reference/pure/fc_mnist_pure.py`——但要记录在 `90_retro/recite.md` 里「我在哪里放弃了」，下次重点练。
3. 放弃不丢人，但**要诚实记录**。

---

## 做完之后

1. 用 `04_framework_check/` 核对：PyTorch 算一遍，对比 logits 和梯度。
2. `90_retro/self_test.md` 做完整一轮自测。
3. `90_retro/recite.md` 完整复述。
4. 写一份实验报告放进 `01_ai_reference/docs/`（和 12-03 那份同格式）。
