# src/ 学习路线图

这个目录按**学习阶段**分板块，不按技术栈分。  
每个板块对 AI 有不同的权限——这是整个协作模型的核心。

---

## 板块总览

```
src/
├── README.md                 ← 你在这里：路线图 + 人机协作协议
│
├── 01_ai_reference/          【只读】AI 先行版
│   完整实现 + 运行态讲解 + 图解 + 训练结果
│
├── 02_guided/                【挖空】支架撤除（fading）
│   AI 给骨架和提示，你填 7 处关键实现
│
├── 03_handwritten/           【手写】从零写，AI 只 review
│   不许翻 01，自己写出整条链路
│
├── 04_framework_check/       【对照】用 PyTorch 验证手写实现
│   框架替你算梯度，你核对是否一致
│
├── 05_projects/              【项目】独立小项目
│   numberOCR：最早的纯 Python 手写反向传播
│
├── 90_retro/                 【反刍】自测 + 复述
│   合上 01，用自己的话讲一遍
│
└── 99_archive/               【归档】早期探索
    ml.py：d2l 画 sigmoid 梯度 + 矩阵连乘数值爆炸
```

编号是**排序前缀**，不是分类法：`01`–`05` 是主线（读 → 改 → 写 → 验 → 用），`9x` 是辅助（`90` 反刍、`99` 归档），中间空号留给以后新增阶段。完整约定见 [AGENTS.md](../AGENTS.md) 第 4.1 节。

---

## 板块与 AI 权限

| 板块 | 你的角色 | AI **可以**做 | AI **不可以**做 |
|---|---|---|---|
| `01_ai_reference` | 读者 | 写完整实现、写讲解、出图 | — |
| `02_guided` | 填空者 | 生成骨架、挖空、给公式和形状提示、出验收标准 | **不填答案** |
| `03_handwritten` | 作者 | review、提问、出题、指出 bug | **不写代码、不给完整答案** |
| `04_framework_check` | 核对者 | 解释框架行为、对比数值差异 | 不替你写手写版 |
| `05_projects` | 维护者 | review、提改进建议 | 不重写整个项目 |
| `90_retro` | 回答者 | 出题、追问、判对错 | **不替你答** |

---

## 四个固定仪式

每个板块都会用到，按顺序做：

### 1. Predict（先猜后跑）

打开任何代码之前，先写下「我猜它输出什么、为什么」。  
依据：**PRIMM**（Sentance, Waite & Kallia 2019, *Computer Science Education*, 220 引）——13 所学校 493 名学生，实验组后测优于对照组。Predict 在 Run 之前。

### 2. Self-explanation（自己解释每一步）

每个 `dW`、每个形状变化，用**自己的话**写一句「为什么」。  
依据：Renkl 强调 worked example 必须配合主动自我解释；Chi 等人的 self-explanation effect。

### 3. Retrieval（合上书复述）

关掉 `01_ai_reference`，在 `90_retro/recite.md` 里从头写一遍整条链路。  
依据：**testing effect**（Roediger、Karpicke、Butler、Bjork 等）——把学习时间的一部分用于从记忆中取回，长期记忆显著提升。Bjork 的 **3R**：Read → Recite → Review。

### 4. Fading（掌握一块就撤一块）

每掌握一处，就把它从 `02_guided` 挪到 `03_handwritten`。  
依据：**expertise reversal effect**（Sweller）——水平提高后，worked example 会从有帮助变成有害，因为指导变成了冗余。支架必须撤。

---

## 完整学习路径

```
① 读 01 的运行态文档        →  02 → 03 → 04 全部通关
   backprop_runtime_model.md    │
   用样本 #11 的真实数字         │
   走一遍前向和反向             │
                                │
② 填 02 的 7 个 TODO  ←────────┘
   softmax / 交叉熵 / 误差信号
   外积 / dx / ReLU 开关 / SGD
   验收：梯度检查 < 1e-6，
        准确率 ≈ 91.67%
        │
③ 在 03 从零写一遍  ←────────┘
   不许翻 01
   只用自己的话和公式
   AI 只 review 不给答案
        │
④ 用 04 核对  ←──────────────┘
   PyTorch 算一遍
   对比 logits 和梯度
   确认手写实现是对的
        │
⑤ 90_retro 反刍（随时）
   self_test.md  自测 23 题
   recite.md     合上书复述
```

---

## 为什么这样分

### Use-Modify-Create

三层结构直接来自计算教育研究：

> **Use**（跑现有程序）→ **Modify**（只改一部分）→ **Create**（自己写）

- 起源：2011 年 NSF ITEST 项目对比后提出
- Martin, Lee & Lytle (2020), SIGCSE
- Lytle, Cateté & Boulden (2019), ITiCSE — 133 引

你原来的仓库只有 Use 和 Create，**缺中间那层 Modify**——这就是 `02_guided` 存在的理由。

### 风险：AI 过依赖

Zhai, Wibowo & Li (2024), *Smart Learning Environments*, **3224 引**的系统综述指出：
过依赖 = 不加质疑地接受 AI 输出，会损害决策、批判性思维、分析推理。  
机制是用户偏好「快的认知捷径」而非「慢的推理」。

`02` / `03` / `90_retro` 的「AI 不许给答案」规则，就是针对这个风险设计的。

### 正面做法：让 AI 当导师而不是答案机

| 产品 | 教学设计 |
|---|---|
| ChatGPT Study Mode | 苏格拉底式提问、提示与支架、知识检查、管理认知负荷、培养元认知 |
| Claude Learning Mode | 像导师一样反问、挑战假设、要求澄清，目标是 transferable skills |

在 `03` 和 `90_retro` 里，**让 AI 用这种方式对你**。

### LLM 生成 worked example 是被验证过的

Jury, Lorusso & Leinonen (2024), ACE, 150 引：一年级 Python 课 ~400 名学生，LLM 生成的 worked example 解释清晰、学生觉得有用；关键是 **prompt chaining + one-shot** 优化输出。

你的 `01_ai_reference` 已经是这个模式。

---

## 各板块运行方式

```bash
# 01 AI 先行版（只读）
python src/01_ai_reference/pure/fc_mnist_pure.py
python src/01_ai_reference/numpy/fc_mnist.py --gradcheck-only
# 图解页：直接用浏览器打开
src/01_ai_reference/web/fc_mnist_explainer.html
src/01_ai_reference/web/research_showcase.html

# 02 挖空版（填完 7 个 TODO 再跑）
python src/02_guided/fc_mnist_guided.py

# 04 框架对照
python src/04_framework_check/pytorch_nn.py
python src/04_framework_check/mnist.py

# 05 项目（必须从仓库根目录运行）
python src/05_projects/numberOCR/numberOCR.py

# 99 归档（需要 d2l 环境）
D:/Miniconda3Envs/d2l/python.exe src/99_archive/ml.py
```

**所有命令都从仓库根目录执行。**

环境约定见仓库根目录的 [AGENTS.md](../AGENTS.md)。

---

## 常见问题

**Q：`02_guided` 运行就报错，是坏了吗？**  
A：不是。没填的 TODO 会抛 `NotImplementedError`，错误信息会告诉你是第几处。从 TODO 1 开始。

**Q：我可以直接看 01 的答案吗？**  
A：`02` 阶段：先自己写 15 分钟，写不出来再看提示，再不行才翻文档，最后才看 01 的代码。  
`03` 阶段：**不许看**。这是唯一的硬规则。

**Q：`03_handwritten` 里 AI 到底能帮什么？**  
A：review（指出 bug 和风格问题）、提问（苏格拉底式反问）、出题（考你）。**不能写代码、不能给完整答案。**

**Q：反刍多久做一次？**  
A：每学完一个板块做一轮 `self_test.md`；每周末做一次 `recite.md` 的完整复述。
