# 99_archive · 归档

早期探索，**保留但不作为学习主线**。留在这里是因为它们记录了起点。

---

## ml.py · d2l 入门练习（18 行）

两件事：

1. 画 `sigmoid` 及其梯度曲线（`d2l.plot`）
2. 随机矩阵连乘 100 次，看数值**爆炸**

```python
M = torch.normal(0, 1, size=(4,4))
for i in range(100):
    M = torch.mm(M, torch.normal(0, 1, size=(4, 4)))
print('乘以100个矩阵后\n', M)
```

第 2 件事其实是**深度学习里梯度爆炸 / 消失**的最小演示——今天在 `01` 里讨论的 He 初始化、`z1` 方差稳定性，根源就在这里。

### 运行

需要 **d2l 环境**（`ml` 环境没装 d2l）：

```bash
D:/Miniconda3Envs/d2l/python.exe src/99_archive/ml.py
```

- `D:\Miniconda3Envs\d2l` · Python 3.11.15 · torch 2.11.0+cu130 · d2l 1.0.3

不要擅自往 `ml` 环境里装 d2l。

---

## 为什么归档而不删

- 它是「从哪来」的记录
- 矩阵连乘爆炸那个实验，后来在 `01_ai_reference/docs/backprop_runtime_model.md` 里被解释成「为什么需要 He 初始化」
- 删掉就看不到这条线索了

---

## 如果以后要重新激活

把文件挪回 `src/` 下，并：

1. 在 `src/README.md` 的板块总览里加一行
2. 在 `AGENTS.md` 的目录结构里更新
3. 确认它不违反「AI 不写代码」的板块规则
