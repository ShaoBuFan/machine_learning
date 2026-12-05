# 02_guided · 挖空版任务卡

对应学习理论：**worked example + fading**（Renkl / Sweller）——  
先看完整解法，再逐步删掉步骤让你自己补。删太多会卡住，删太少等于没练。

这一层也是 Use-Modify-Create 里的 **Modify**。

---

## 任务

把 `01_ai_reference/pure/fc_mnist_pure.py` 的 7 处关键实现挖空，你来填。  
骨架、注释、形状提示全部保留。

文件：`fc_mnist_guided.py`

---

## 要填的 7 处

| # | 位置 | 填什么 | 依赖 |
|---:|---|---|---|
| 1 | `softmax()` | 10 个 logits → 10 个概率，和为 1 | 无 |
| 2 | `cross_entropy()` | 只看正确类别概率，取 −log | 1 |
| 3 | `train()` 里的误差信号 | `dZ2 = p − onehot(y)` | 1, 2 |
| 4 | `Linear.backward` 参数梯度 | 外积 `dW = dz · xᵀ`，`db = dz` | 3 |
| 5 | `Linear.backward` 传回输入 | `dx = Wᵀ · dz` | 4 |
| 6 | `ReLU.backward` | 开关：`dz = da * (z > 0)` | 5 |
| 7 | `Linear.step` | SGD：`W ← W − lr·dW` | 4 |

**建议顺序**：1 → 2 →（此时能前向、能看到 loss）→ 3 → 4 → 5 → 6 → 7（此时能训练）

---

## 验收标准

### 第一关：梯度检查

```bash
python src/02_guided/fc_mnist_guided.py
```

必须看到：

```
[OK] 梯度检查通过（最大相对误差 x.xxxe-xx）
```

要求最大相对误差 **< 1e-6**。

梯度检查是你唯一的客观验收工具——它用数值差分验证你写的反向传播，**不会骗人**。

### 第二关：准确率

5 个 epoch 跑完，测试准确率应该接近 **91.67%**（和 01 的纯 Python 版一致）。

```
epoch  5 | loss 0.1825 | test acc 91.67%
```

如果数字明显不同（比如 10% 左右），说明某处写错了。

---

## 常见错误

| 症状 | 多半是 |
|---|---|
| 梯度检查误差 ~1e-2 | 忘了除以 batch 大小，或 `+=` 写成 `=` |
| 梯度检查误差 ~1e0 | 形状搞反了，或 `dz` 和 `dx` 写混 |
| 准确率卡在 10% | `softmax` 没减最大值导致溢出，或 `cross_entropy` 取错类别 |
| loss 变成 `nan` | `softmax` 溢出，或 `log(0)` |
| 梯度全为 0 | ReLU 开关条件写错，或用了 ReLU 之后的值判断 |
| 准确率对但 loss 偏大 | `cross_entropy` 的下限保护写错 |

---

## 卡住了怎么办（按顺序）

1. **先自己写 15 分钟。** 写不出来再看 TODO 下面的提示（公式和形状都给了）。
2. **还是不行**，翻 `01_ai_reference/docs/backprop_runtime_model.md`——每个 TODO 的提示里写了对应章节号。
3. **最后一招**才打开 `01_ai_reference/pure/fc_mnist_pure.py`。

**规则：不要一上来就打开 01 的代码。** 那样这份文件就白做了。

---

## AI 在这个板块的权限

| AI 可以做 | AI 不可以做 |
|---|---|
| 解释某个 TODO 的含义 | **填代码** |
| 给更细的提示（不给答案） | **给完整函数** |
| 帮你看报错信息 | 直接告诉你哪行写错了 |
| 出验收标准的检查脚本 | 替你跑通 |

如果你问「TODO 3 怎么写」，合格的回答是：「先说说你理解 `dZ2[k]` 应该等于什么？」

---

## 做完之后

1. 在 `90_retro/self_test.md` 做第一轮自测（23 题）。
2. 在 `90_retro/recite.md` 合上 01 复述一遍整条链路。
3. 然后进入 `03_handwritten/`——从零写，不许翻 01。
