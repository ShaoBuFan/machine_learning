# AGENTS.md

本文件是这个仓库的工作约定，供人和 AI agent 共同遵守。  
**环境信息、研究风格、出图规范以本文件为准；如果 README 或旧笔记冲突，以这里为准。**

---

## 0. 项目定位

这是一个机器学习学习仓库，不是生产项目。

当前重点目录：`src/from_scratch/`

- 从零手写全连接网络、ReLU、softmax、交叉熵、反向传播。
- 两个实现：
  - `pure/fc_mnist_pure.py`：纯 Python，只用标准库，单文件，面向教学。
  - `numpy/fc_mnist.py`：NumPy 参考实现，用于对比和更大规模实验。
- 配套文档、实验报告、结构图、权重可视化、CSV 导出。

目标不是刷 SOTA，而是建立**运行态心智模型**：每个 list 装什么、每个梯度怎么来、batch 如何平均。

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
D:/Miniconda3Envs/ml/python.exe src/from_scratch/pure/fc_mnist_pure.py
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

`src/ml.py` 里有 `import d2l`，而 **`ml` 环境没有安装 d2l**。  
如果只是跑 `d2l` 教程/旧实验，用另一个环境：

| 项目 | 值 |
|---|---|
| `d2l` 环境目录 | `D:\Miniconda3Envs\d2l` |
| Python | 3.11.15 |
| torch | 2.11.0+cu130 |
| d2l | 1.0.3 |

```bash
D:/Miniconda3Envs/d2l/python.exe src/ml.py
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

- 图片：`src/from_scratch/assets/`
- CSV / 数据导出：`src/from_scratch/exports/`
- 新增图片后，更新 `README.md` 和实验报告里的路径。
- 移动文件后，必须检查 Markdown 链接和 HTML `href` 是否仍然有效。

---

## 4. 目录结构

```
src/from_scratch/
├── README.md
├── pure/
│   └── fc_mnist_pure.py
├── numpy/
│   └── fc_mnist.py
├── web/
│   └── fc_mnist_explainer.html
├── docs/
│   ├── backprop_runtime_model.md
│   └── experiment_report_2026-12-03.md
├── assets/
└── exports/
```

新增内容放哪里：

| 类型 | 位置 |
|---|---|
| 纯 Python 代码 | `pure/` |
| NumPy 代码 | `numpy/` |
| 网页 | `web/` |
| 文档/报告 | `docs/` |
| SVG/PNG 图 | `assets/` |
| CSV/JSON 导出 | `exports/` |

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

5. **不要擅自 commit。**  
   当前 `src/from_scratch/` 还是 untracked；提交前先问用户。

6. **修改后至少做一次验证：**
   - 纯 Python：跑 `fc_mnist_pure.py`，确认梯度检查 + 91.67% 左右。
   - NumPy：跑 `--gradcheck-only`，确认最大相对误差在 1e-7 量级。
   - 文档/图片移动后：检查所有相对链接存在。

---

## 6. 当前状态（2026-12-03）

- NumPy 参考实现：784-128-10，完整 MNIST，5 epochs，Adam，**97.71%**。
- 纯 Python 实现：784-32-10，2,000/300，5 epochs，SGD，**91.67%**，25,450 参数。
- 两个实现的梯度检查都通过：
  - NumPy：`2.473e-07`
  - 纯 Python：`1.374e-08`
- 隐藏层可视化发现 **dead ReLU**：
  - 神经元 18 在 2,000 张训练图中只激活 **2 张（0.1%）**。
  - `max|w| = 0.100`，接近初始化上界 `0.0875`。
  - 其他神经元激活频率 17%~86%，`max|w|` 0.14~0.36。
- 当前没有 commit；`src/from_scratch/` 为 untracked。

### 下一步优先级

1. LeakyReLU / 正偏置初始化，观察 dead neuron 数量变化。
2. L2 正则 + 重新跑梯度检查。
3. 第二隐藏层（784 → 64 → 32 → 10）。
4. momentum / Adam 的纯 Python 版本。
5. 整理并提交 git，更新 README。

---

## 7. 给 AI agent 的工作流

1. 先读 `README.md`、本文件、`docs/experiment_report_2026-12-03.md`。
2. 确认当前 shell 的 Python 是 `ml` 环境；不是的话先激活或直接用全路径解释器。
3. 改代码前先读相关文件；不要覆盖用户未提交的改动。
4. 改反向传播/梯度后，先跑梯度检查，再跑训练。
5. 改文件位置后，跑链接检查（Markdown + HTML）。
6. 报告结果时写实际输出，不编造数字。
7. 不擅自 commit、不擅自安装/升级包。
8. 保持 `pure/fc_mnist_pure.py` 的单文件、零第三方依赖特性。
