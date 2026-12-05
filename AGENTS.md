# AGENTS.md

本文件是这个仓库的工作约定，供人和 AI agent 共同遵守。  
**环境信息、研究风格、出图规范以本文件为准；如果 README 或旧笔记冲突，以这里为准。**

---

## 0. 项目定位

这是一个机器学习学习仓库，不是生产项目。

`src/` 按**学习阶段**分板块，不按技术栈分。详见 `src/README.md`。

- `01_ai_reference/`：【只读】AI 先行版，完整实现 + 运行态讲解 + 图解 + 训练结果
- `02_guided/`：【挖空】AI 给骨架和提示，你填 7 处关键实现（fading）
- `03_handwritten/`：【手写】从零写，AI 只 review
- `04_framework_check/`：【对照】用 PyTorch 核对梯度
- `05_projects/`：【项目】独立小项目（numberOCR）
- `90_retro/`：【反刍】自测 + 复述
- `99_archive/`：【归档】早期探索（ml.py）

目标不是刷 SOTA，而是建立**运行态心智模型**：每个 list 装什么、每个梯度怎么来、batch 如何平均。

### 人机协作的核心约定：AI 权限按板块切换

| 板块 | AI 可以做 | AI **不可以**做 |
|---|---|---|
| `01_ai_reference` | 写完整实现、写讲解、出图 | — |
| `02_guided` | 生成骨架、挖空、给公式和形状提示、出验收标准 | **不填答案** |
| `03_handwritten` | review、提问、出题、指出 bug | **不写代码、不给完整答案** |
| `04_framework_check` | 解释框架行为、对比数值差异 | 不替你写手写版 |
| `05_projects` | review、提改进建议 | 不重写整个项目、不修留给你练手的 bug |
| `90_retro` | 出题、追问、判对错 | **不替你答** |

用户问「TODO 3 怎么写」时，合格的回答是反问「先说说你理解 `dZ2[k]` 应该等于什么？」，不是直接给代码。

`05_projects/numberOCR/utils.py` 里的 `random.shuffle` 位置 bug 是**刻意保留的学习材料**，不要修掉。

---

## 1. 环境：必须使用 `ml` conda 环境

**跑本项目任何 Python 代码之前，先激活 `ml` 环境。**  
不要用 base Python（3.13，没装 torch），也不要把依赖装到 base。

### 1.1 路径

| 项目 | 值 |
|---|---|
| Conda 根目录 | `D:\Miniconda3` |
| `ml` 环境目录 | `D:\Miniconda3Envs\ml` |
| Python 解释器 | `D:\Miniconda3Envs\ml\python.exe` |
| Python 版本 | 3.11.15 |
| GPU | NVIDIA GeForce RTX 2070 |
| CUDA | `torch.cuda.is_available() == True`，`torch.version.cuda == "13.0"` |

> README 里写的是 CUDA 13.1；实际 `ml` 环境里 PyTorch 报告的是 CUDA 13.0。以实际环境为准。

### 1.2 激活方式

**Git Bash（已验证）：**

```bash
source /d/Miniconda3/etc/profile.d/conda.sh
conda activate ml
```

激活后：

```bash
echo "$CONDA_DEFAULT_ENV"   # D:\Miniconda3Envs\ml
which python                # /d/Miniconda3Envs/ml/python
python --version            # Python 3.11.15
```

**PowerShell / CMD（前提是 conda 已 init）：**

```powershell
conda activate ml
```

CMD 如果没有 init，用：

```bat
D:\Miniconda3\Scripts\activate.bat ml
```

**PyCharm：**

- Interpreter 选择 `D:\Miniconda3Envs\ml\python.exe`。
- 不需要在终端里手动 activate；PyCharm 会直接使用这个解释器。

**不激活、直接指定解释器（最稳）：**

```bash
D:/Miniconda3Envs/ml/python.exe src/01_ai_reference/pure/fc_mnist_pure.py
```

### 1.3 关键包（`ml` 环境）

| 包 | 版本 |
|---|---|
| numpy | 1.26.4 |
| torch | 2.10.0+cu130 |
| torchvision | 0.25.0+cu130 |
| matplotlib | 3.7.2 |
| pandas | 2.0.3 |
| scikit-learn | 1.8.0 |
| jupyter | 1.0.0 |
| ipykernel | 7.2.0 |

快速验证：

```bash
python -c "import sys, torch, numpy; print(sys.executable); print(numpy.__version__); print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)"
```

### 1.4 例外：`d2l` 环境

`src/99_archive/ml.py` 里有 `import d2l`，而 **`ml` 环境没有安装 d2l**。  
如果只是跑 `d2l` 教程/旧实验，用另一个环境：

| 项目 | 值 |
|---|---|
| `d2l` 环境目录 | `D:\Miniconda3Envs\d2l` |
| Python | 3.11.15 |
| torch | 2.11.0+cu130 |
| d2l | 1.0.3 |

```bash
D:/Miniconda3Envs/d2l/python.exe src/99_archive/ml.py
```

**不要擅自往 `ml` 里装 d2l 或降级 torch。** 本项目的主环境是 `ml`；`d2l` 只用于那个旧文件。

### 1.5 数据路径

- MNIST 原始 idx 文件：仓库根目录 `data/MNIST/raw`。
- 脚本用 `Path(__file__).resolve().parents[...]` 定位数据，不依赖当前工作目录。
- 不要在代码里硬编码 `D:\...` 的绝对路径。

---

## 2. 研究风格

1. **数学先行，代码后行。**  
   先写清楚公式、形状、下标，再翻译成代码。不要先堆库调用再补解释。

2. **运行态优先。**  
   关心“此刻内存里是什么”：list 长度、矩阵行列、循环第几层、缓存了什么、batch 怎么累加。文档里尽量用真实数字追踪，而不是只写抽象公式。

3. **纯 Python 版保持单文件、零第三方依赖。**  
   `pure/fc_mnist_pure.py` 是教学主线，刻意不拆模块、不用 NumPy。不要为了“架构漂亮”把它拆散。

4. **NumPy 版只做参考/放大实验。**  
   `numpy/fc_mnist.py` 可以用向量化，但核心公式必须和纯 Python 版一致。

5. **先梯度检查，再训练。**  
   任何反向传播改动，先跑数值梯度检查。检查不通过就不要调参。

6. **可复现。**  
   固定 seed；记录 `TRAIN_SIZE`、`HIDDEN`、`EPOCHS`、`BATCH_SIZE`、`LEARNING_RATE`、优化器。报告里写实际跑出来的数字，不要写“应该是”。

7. **诚实报告。**  
   准确率低就解释取舍；出现 dead ReLU、过拟合、噪声，就记录。不要只挑好看的数字。

8. **图必须来自真实数据。**  
   权重图、贡献图、连接图都从训练后的 `W1/b1` 生成。  
   如果用了示意权重，必须在图或正文里明确标注“示意值”。

9. **语言约定。**
   - 文档、注释、报告：中文。
   - 文件名、变量名、函数名：英文。
   - 公式：Markdown + LaTeX（`$...$` / `$$...$$`）。

10. **小实验优先。**  
    先在小数据/小网络上验证，再扩大规模。纯 Python 版默认 2,000 张图、隐藏层 32，是刻意的速度取舍。

---

## 3. 出图风格

整体风格：**科研图 / 教学图**，信息密度高，但保持干净。

### 3.1 画布与配色

- 背景：`#f8fafc`
- 主文字：`#0f172a`
- 次文字：`#64748b` / `#94a3b8`
- 正权重 / 激活：teal / cyan（如 `#0d9488`, `#57e6d8`）
- 负权重：red / orange（如 `#dc2626`, `#ea580c`）
- 参数 / logits：blue（`#2563eb`）
- 损失 / 警告：amber（`#f59e0b`）
- softmax / 概率：violet（`#8b5cf6`）

同一张图里颜色语义要一致：**正=teal，负=red，参数=blue，损失=amber**。

### 3.2 字体

- 正文/标题：系统无衬线字体（Segoe UI / Microsoft YaHei / PingFang SC）。
- 代码/形状/下标：等宽字体（Cascadia Code / Consolas）。
- 不要用花哨字体；不要全大写英文标题。

### 3.3 图类型

- **结构图 / 节点图 / 流程图**：优先 SVG。
- **权重热图 / 柱状图 / 散点图**：优先 PNG（PIL 生成）。
- **28×28 权重指纹**：8 列 × 4 行，每个神经元一张 28×28。
  - 每个小图按**自身 max|w|** 归一化。
  - 必须标注：神经元编号、`b1[i]`、`max|w|`。
  - 必须注明“每图独立归一化”，避免读者误比较绝对强度。
  - 颜色：正 teal，负 red，零白/浅灰。
- **连接图**：
  - 圆圈 = 神经元，线 = 权重。
  - 线宽 = `|w|`，颜色 = 正负。
  - 只画 top-K 边时，必须注明“实际有 784 条入边，这里只画了最强 K 条”。
  - 神经元旁标 `b1[i]`。
- **图表**：
  - 坐标轴必须有标签和单位。
  - 加网格线，但不要过密。
  - 异常点要标注（例如 dead ReLU 的神经元 18）。
  - 不用 3D 柱状图、饼图、花哨渐变。

### 3.4 文件组织

- 图片：`src/01_ai_reference/assets/`
- CSV / 数据导出：`src/01_ai_reference/exports/`
- 新增图片后，更新 `README.md` 和实验报告里的路径。
- 移动文件后，必须检查 Markdown 链接和 HTML `href` 是否仍然有效。

---

## 4. 目录结构

```
src/
├── README.md                    学习路线图 + 人机协作协议
├── 01_ai_reference/             【只读】AI 先行版
│   ├── README.md
│   ├── pure/fc_mnist_pure.py    纯 Python，784-32-10，91.67%
│   ├── numpy/fc_mnist.py        NumPy 参考，784-128-10，97.71%
│   ├── web/                     fc_mnist_explainer.html / research_showcase.html
│   ├── docs/                    backprop_runtime_model.md / experiment_report_*.md
│   ├── assets/                  10 张结构图、权重图、诊断图
│   └── exports/                 2 个 CSV
├── 02_guided/                   【挖空】7 个 TODO
│   ├── README.md                任务卡
│   └── fc_mnist_guided.py
├── 03_handwritten/              【手写】AI 只 review
│   └── README.md                任务卡 + 自测清单
├── 04_framework_check/          【对照】PyTorch
│   ├── README.md
│   ├── pytorch_nn.py            最小示例，注释映射到 W1/b1/z1/a1
│   ├── mnist.py
│   └── mnist_cnn.py
├── 05_projects/                 【项目】
│   ├── README.md
│   └── numberOCR/               最早的纯 Python 手写反向传播
├── 90_retro/                    【反刍】
│   ├── self_test.md             23 题，AI 只判分不给答案
│   └── recite.md                合上 01 复述
└── 99_archive/                  【归档】
    ├── README.md
    └── ml.py                    d2l 入门练习
```

### 4.1 编号约定

数字**不是分类法**，只是排序前缀。规则三条：

| 段 | 含义 |
|---|---|
| `01`–`05` | **主线**，按学习顺序排列，有方向依赖：读 → 改 → 写 → 验 → 用 |
| `90`–`99` | **辅助**，不属于学习阶段本身：`90` 是横跨所有阶段的反刍，`99` 是终点归档 |
| `06`–`89` | **空号**，留白。将来插新阶段用空号，**不要重排已有编号** |

- `04_framework_check` 排在 `03_handwritten` 之后，是因为「手写完了才需要拿框架核对」，不是因为层级更高。
- 新板块必须同时决定两件事：编号，以及它在 `src/README.md` 权限表里的那一行。**没有权限定义就不算一个板块。**
- 编号一旦启用就不再改——改编号会断掉所有文档链接和 git 历史追踪。

新增内容放哪里：

| 类型 | 位置 |
|---|---|
| AI 写的完整实现 / 讲解 / 图 | `01_ai_reference/` |
| 挖空练习 | `02_guided/` |
| 用户手写的代码 | `03_handwritten/` |
| 框架对照代码 | `04_framework_check/` |
| 独立项目 | `05_projects/` |
| 自测题、复述笔记 | `90_retro/` |
| SVG/PNG 图 | `01_ai_reference/assets/` |
| CSV/JSON 导出 | `01_ai_reference/exports/` |
| 废弃但要留档的代码 | `99_archive/` |

---

## 5. 代码约定

1. **纯 Python 版只 import 标准库**：`math`、`time`、`pathlib`。  
   不引入 NumPy、Pandas、Torch。

2. **不要用 `None` 做缓存初值**，容易被 Pylance 报 `reportOptionalSubscript`。  
   用空 list 初始化，并在 `backward` 里检查长度，例如：

   ```python
   self.x = []
   ...
   if len(self.x) != self.n_in:
       raise RuntimeError("Linear.backward() 必须在 forward() 之后调用")
   ```

3. **梯度检查抽样要挑非零梯度。**  
   背景像素、死亡 ReLU 的梯度天然为 0；抽查这些没有意义。

4. **数据路径用 `Path(__file__)`。**  
   不要依赖 `os.getcwd()` 或硬编码盘符。

5. **不要擅自 commit。** 提交前先问用户。

6. **不要擅自修 `05_projects/numberOCR/utils.py` 的 `shuffle` bug。**  
   它是留给用户反刍的材料，README 里已说明。

7. **修改后至少做一次验证：**
   - 纯 Python：`python src/01_ai_reference/pure/fc_mnist_pure.py`，确认梯度检查 + 91.67% 左右
   - NumPy：`python src/01_ai_reference/numpy/fc_mnist.py --gradcheck-only`，最大相对误差 1e-7 量级
   - 挖空版：`python src/02_guided/fc_mnist_guided.py` 应该抛 `NotImplementedError: TODO 1`
   - 项目：`python src/05_projects/numberOCR/numberOCR.py`（必须从仓库根目录）
   - 文档/图片移动后：检查所有相对链接存在

8. **移动文件后必须同步这些位置：**
   - `AGENTS.md` 的目录结构与运行命令
   - `src/README.md` 的板块总览
   - 各 README 里的运行命令与相对链接
   - 网页里的 `href` 源码链接
   - 数据路径的 `parents[N]` 层级（`02_guided/` 比 `01_ai_reference/pure/` 浅一级）

---

## 6. 当前状态（2026-12-05）

- NumPy 参考实现：784-128-10，完整 MNIST，5 epochs，Adam，**97.71%**。
- 纯 Python 实现：784-32-10，2,000/300，5 epochs，SGD，**91.67%**，25,450 参数。
- 两个实现的梯度检查都通过：
  - NumPy：`2.473e-07`
  - 纯 Python：`1.374e-08`
- 隐藏层可视化发现 **dead ReLU**：
  - 神经元 18 在 2,000 张训练图中只激活 **2 张（0.1%）**。
  - `max|w| = 0.100`，接近初始化上界 `0.0875`。
  - 其他神经元激活频率 17%~86%，`max|w|` 0.14~0.36。
- 已提交并推送：`2c537d8 feat(from_scratch): add manual backprop experiments and docs`
- 2026-12-05 重构：按学习阶段重排 `src/`，新增 `02_guided` / `03_handwritten` / `90_retro`
- 新增未提交：`src/02_guided/`、`src/03_handwritten/`、`src/90_retro/`、各板块 README、`src/README.md`
- `src/05_projects/numberOCR/utils.py` 发现两处问题（shuffle 位置、total_loss 未使用），刻意保留

### 下一步优先级

1. 填 `02_guided` 的 7 个 TODO，梯度检查 < 1e-6
2. 在 `03_handwritten` 从零写一遍（不许翻 01）
3. LeakyReLU / 正偏置初始化，观察 dead neuron 数量变化
4. L2 正则 + 重新跑梯度检查
5. 第二隐藏层（784 → 64 → 32 → 10）
6. momentum / Adam 的纯 Python 版本
7. 整理并提交 git

---

## 7. 给 AI agent 的工作流

1. 先读 `src/README.md`（路线图 + AI 权限表）、本文件、`src/01_ai_reference/docs/experiment_report_2026-12-03.md`。
2. 确认当前 shell 的 Python 是 `ml` 环境；不是的话先激活或直接用全路径解释器。
3. 改代码前先读相关文件；不要覆盖用户未提交的改动。
4. 改反向传播/梯度后，先跑梯度检查，再跑训练。
5. 改文件位置后，跑链接检查（Markdown + HTML）。
6. 报告结果时写实际输出，不编造数字。
7. 不擅自 commit、不擅自安装/升级包。
8. 保持 `01_ai_reference/pure/fc_mnist_pure.py` 的单文件、零第三方依赖特性。
9. **在 `02_guided` / `03_handwritten` / `90_retro` 里严守「不给答案」边界。**  
   用户的目的是自己写；给出答案等于让这次学习失效。
