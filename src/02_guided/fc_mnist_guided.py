"""
挖空版：从 AI 先行版里挖掉 7 处关键实现，你来填。

============================================================
为什么有这份文件
============================================================

学习科学里叫 worked example + fading（Renkl / Sweller）：
先看完整解法，再逐步删掉步骤让你自己补。删得太多会卡住，
删得太少等于没练。所以这里只挖「最核心的 7 处」，
骨架、注释、形状提示全部保留。

对应 Use-Modify-Create 的中间那层 —— Modify。

============================================================
要填的 7 处（按依赖顺序，从上往下做）
============================================================

  TODO 1  softmax()              归一化：10 个分数 → 10 个概率
  TODO 2  cross_entropy()        损失：只看正确类别的概率
  TODO 3  train() 里的误差信号    dZ2 = p - onehot(y)
  TODO 4  Linear.backward 参数梯度  外积 dW = dz · x^T
  TODO 5  Linear.backward 传回输入  dx = W^T · dz
  TODO 6  ReLU.backward 开关       dz = da * (z > 0)
  TODO 7  Linear.step 参数更新     W <- W - lr * dW

做完 1、2 就能前向并算出 loss；做完 3~6 就能反向；
做完 7 才能真正训练起来。

============================================================
验收标准
============================================================

  1. python src/02_guided/fc_mnist_guided.py
     梯度检查必须通过，最大相对误差 < 1e-6

  2. 5 个 epoch 跑完，测试准确率应该接近 91.67%
     （和 01_ai_reference/pure/fc_mnist_pure.py 一致）

  3. 如果数字对不上，先别怀疑数据，回头查形状：
     每个梯度必须和它对应的参数同形状。

============================================================
卡住了怎么办
============================================================

  · 先自己写 15 分钟，写不出来再看提示（提示就在 TODO 下面）。
  · 还是不行，去翻 01_ai_reference/docs/backprop_runtime_model.md
    对应的那一节（提示里写了章节号）。
  · 最后一招才看 01_ai_reference/pure/fc_mnist_pure.py。

  规则：不要一上来就打开 01 的代码。

============================================================
运行
============================================================

    python src/02_guided/fc_mnist_guided.py

没填完的 TODO 会抛 NotImplementedError，错误信息会告诉你是第几处。
"""

import math
import time
from pathlib import Path


# =========================
# 0. 超参数（想跑快一点就改这里）
# =========================

TRAIN_SIZE = 2000
TEST_SIZE = 300
HIDDEN = 32
EPOCHS = 5
BATCH_SIZE = 10
LEARNING_RATE = 0.1
SEED = 12345
EPS = 1e-6  # 数值梯度检查的 ε


# =========================
# 1. 只用 list 的随机数（不用管，已写好）
# =========================

class RNG:
    """线性同余发生器（LCG）。只为权重初始化和打乱数据。"""

    def __init__(self, seed):
        self.state = seed & 0x7FFFFFFF

    def next_int(self):
        self.state = (1103515245 * self.state + 12345) & 0x7FFFFFFF
        return self.state

    def uniform(self, lo, hi):
        return lo + (hi - lo) * (self.next_int() / 0x7FFFFFFF)

    def shuffle(self, items):
        for i in range(len(items) - 1, 0, -1):
            j = self.next_int() % (i + 1)
            items[i], items[j] = items[j], items[i]


# =========================
# 2. 基础线性代数（不用管，已写好）
# =========================

def dot(a, b):
    """两个向量点积：Σ_i a_i b_i"""
    s = 0.0
    for x, y in zip(a, b):
        s += x * y
    return s


def matvec(W, x):
    """矩阵乘向量：W (out, in) · x (in,) -> (out,)"""
    return [dot(row, x) for row in W]


def vecmat(v, W):
    """向量乘矩阵：v^T (out,) · W (out, in) -> (in,)

    对应反向传播里的 dA1 = W2^T dZ2。
    不真的去转置 W，而是直接按 v 的每个分量累加。
    """
    out = [0.0] * len(W[0])
    for i, vi in enumerate(v):
        if vi == 0.0:
            continue
        row = W[i]
        for j in range(len(row)):
            out[j] += vi * row[j]
    return out


# =========================
# 3. 激活函数与损失函数
# =========================

def relu(z):
    """ReLU(v) = max(0, v)"""
    return [v if v > 0.0 else 0.0 for v in z]


def softmax(logits):
    """p_k = exp(z_k) / Σ_j exp(z_j)，先减最大值防止 exp 溢出。"""

    # TODO 1 · softmax
    # 目标：把 10 个 logits 变成 10 个概率，和为 1
    # 提示：p_k = exp(z_k - max(z)) / Σ_j exp(z_j - max(z))
    # 形状：logits 是长度 10 的 list，返回长度 10 的 list
    # 数值稳定：先算出 max(logits)，每个元素减去它再取 exp
    # 参考：backprop_runtime_model.md 第 2.5 节
    raise NotImplementedError("TODO 1：实现 softmax")


def cross_entropy(probs, y):
    """交叉熵：L = -log p[y]"""

    # TODO 2 · 交叉熵
    # 目标：只看正确类别的概率，取负 log
    # 提示：L = -log(p[y])，y 是真实标签（0~9 的整数）
    # 形状：probs 是长度 10 的 list，返回一个 float
    # 数值稳定：p 太小（接近 0）时 log 会出 -inf，需要一个下限保护
    # 参考：backprop_runtime_model.md 第 2.6 节
    raise NotImplementedError("TODO 2：实现 cross_entropy")


# =========================
# 4. 全连接层
# =========================

class Linear:
    """全连接层：z = W x + b

    W 的形状是 (out, in)，所以 W[i][j] 是“输入 j -> 输出 i”的权重。
    forward 缓存输入 x，backward 用它算 dW = dz x^T。
    """

    def __init__(self, n_in, n_out, rng):
        # He 均匀初始化：方差约等于 2/n_in，适合 ReLU
        limit = math.sqrt(6.0 / n_in)
        self.W = [[rng.uniform(-limit, limit) for _ in range(n_in)]
                  for _ in range(n_out)]
        self.b = [0.0] * n_out
        self.n_in = n_in
        self.n_out = n_out

        # forward 时缓存输入，backward 用它算 dW = dz x^T
        self.x = []
        self.gradW = [[0.0] * n_in for _ in range(n_out)]
        self.gradb = [0.0] * n_out

    def forward(self, x):
        self.x = x
        z = matvec(self.W, x)
        for i in range(self.n_out):
            z[i] += self.b[i]
        return z

    def backward(self, dz):
        """dz = dL/dz，长度 n_out。

        做两件事：
          1. 把 dL/dW = dz x^T 和 dL/db = dz 累加到 gradW / gradb
          2. 返回 dL/dx = W^T dz，长度 n_in
        """
        x = self.x
        if len(x) != self.n_in:
            raise RuntimeError("Linear.backward() 必须在 forward() 之后调用")
        dx = [0.0] * self.n_in

        for i in range(self.n_out):
            dzi = dz[i]
            rowW = self.W[i]
            rowG = self.gradW[i]

            # TODO 4 · 参数梯度（外积）
            # 目标：把 dL/dW[i][j] 和 dL/db[i] 累加进去
            # 提示：dW[i][j] = dL/dz[i] * x[j]      ← 外积
            #       db[i]    = dL/dz[i]
            # 形状：rowG 是长度 n_in 的 list（gradW 的第 i 行）
            #       self.gradb 是长度 n_out 的 list
            # 注意：用 += 累加，不是一个 batch 只有一个样本
            # 参考：backprop_runtime_model.md 第 5、8 节
            raise NotImplementedError("TODO 4：实现 Linear 的参数梯度")

            # TODO 5 · 把敏感度传回输入
            # 目标：算出 dL/dx[j]，交给上一层继续反传
            # 提示：dx[j] += W[i][j] * dL/dz[i]
            # 形状：dx 是长度 n_in 的 list（对这一层的输入的梯度）
            # 参考：backprop_runtime_model.md 第 6 节
            raise NotImplementedError("TODO 5：实现 Linear 的 dx")

        return dx

    def zero_grad(self):
        for i in range(self.n_out):
            self.gradb[i] = 0.0
            row = self.gradW[i]
            for j in range(self.n_in):
                row[j] = 0.0

    def step(self, lr):
        """SGD：W <- W - lr * dW，b <- b - lr * db"""

        # TODO 7 · 参数更新
        # 目标：沿负梯度方向走一小步
        # 提示：W[i][j] -= lr * dW[i][j]
        #       b[i]    -= lr * db[i]
        # 形状：self.W (n_out, n_in)，self.b (n_out,)
        # 注意：训练循环传进来的 lr 已经除过 batch 大小了
        # 参考：backprop_runtime_model.md 第 10 节
        raise NotImplementedError("TODO 7：实现 SGD 参数更新")


class ReLU:
    """ReLU 层：forward 缓存 z，backward 用 z > 0 当开关。"""

    def __init__(self):
        self.z = []

    def forward(self, z):
        self.z = z
        return [v if v > 0.0 else 0.0 for v in z]

    def backward(self, da):
        if len(self.z) != len(da):
            raise RuntimeError("ReLU.backward() 必须在 forward() 之后调用")

        # TODO 6 · ReLU 的开关
        # 目标：只让 z > 0 的位置把梯度传回去，其余置 0
        # 提示：dZ1[i] = dA1[i] * 1[z1[i] > 0]
        # 形状：da 和 self.z 都是长度 32 的 list，返回长度 32 的 list
        # 注意：判断条件用 self.z（ReLU 之前的值），不是 ReLU 之后的输出
        # 参考：backprop_runtime_model.md 第 7 节
        raise NotImplementedError("TODO 6：实现 ReLU 的反向")


# =========================
# 5. 两层 MLP（不用管，已写好）
# =========================

class MLP:
    """按顺序叠层：Linear -> ReLU -> Linear"""

    def __init__(self, sizes, rng):
        self.layers = []
        for i in range(len(sizes) - 1):
            self.layers.append(Linear(sizes[i], sizes[i + 1], rng))
            if i < len(sizes) - 2:       # 最后一层不要 ReLU
                self.layers.append(ReLU())

    def forward(self, x):
        h = x
        for layer in self.layers:
            h = layer.forward(h)
        return h                         # 返回 logits

    def backward(self, dlogits):
        d = dlogits
        for layer in reversed(self.layers):
            d = layer.backward(d)

    def zero_grad(self):
        for layer in self.layers:
            if isinstance(layer, Linear):
                layer.zero_grad()

    def step(self, lr):
        for layer in self.layers:
            if isinstance(layer, Linear):
                layer.step(lr)

    def linear_layers(self):
        return [layer for layer in self.layers if isinstance(layer, Linear)]

    def count_params(self):
        n = 0
        for layer in self.linear_layers():
            n += layer.n_in * layer.n_out + layer.n_out
        return n


# =========================
# 6. 读取 MNIST（不用管，已写好）
# =========================

def read_idx_images(path, limit):
    """读取 idx3-ubyte 图像文件，只读前 limit 张，返回 list[list[float]]。"""
    with open(path, "rb") as f:
        magic = int.from_bytes(f.read(4), "big")
        n = int.from_bytes(f.read(4), "big")
        rows = int.from_bytes(f.read(4), "big")
        cols = int.from_bytes(f.read(4), "big")

        if magic != 2051:
            raise ValueError(f"{path} 不是 MNIST 图像文件（magic={magic}）")

        limit = min(limit, n)
        size = rows * cols
        raw = f.read(limit * size)

    images = []
    for i in range(limit):
        start = i * size
        images.append([b / 255.0 for b in raw[start:start + size]])
    return images


def read_idx_labels(path, limit):
    """读取 idx1-ubyte 标签文件，返回 list[int]。"""
    with open(path, "rb") as f:
        magic = int.from_bytes(f.read(4), "big")
        n = int.from_bytes(f.read(4), "big")

        if magic != 2049:
            raise ValueError(f"{path} 不是 MNIST 标签文件（magic={magic}）")

        limit = min(limit, n)
        raw = f.read(limit)
    return list(raw)


def load_data():
    raw_dir = Path(__file__).resolve().parents[2] / "data" / "MNIST" / "raw"

    train_images = read_idx_images(
        raw_dir / "train-images-idx3-ubyte", TRAIN_SIZE)
    train_labels = read_idx_labels(
        raw_dir / "train-labels-idx1-ubyte", TRAIN_SIZE)
    test_images = read_idx_images(
        raw_dir / "t10k-images-idx3-ubyte", TEST_SIZE)
    test_labels = read_idx_labels(
        raw_dir / "t10k-labels-idx1-ubyte", TEST_SIZE)
    return train_images, train_labels, test_images, test_labels


# =========================
# 7. 预测、评估、梯度检查（不用管，已写好 —— 这是你的验收工具）
# =========================

def predict(model, x):
    logits = model.forward(x)
    best = 0
    for k in range(1, len(logits)):
        if logits[k] > logits[best]:
            best = k
    return best


def accuracy(model, images, labels):
    correct = 0
    for x, y in zip(images, labels):
        if predict(model, x) == y:
            correct += 1
    return correct / len(images)


def loss_of_sample(model, x, y):
    logits = model.forward(x)
    return cross_entropy(softmax(logits), y)


def gradient_check(model, x, y, rng):
    """用中心差分验证你写的反向传播。

    dL/dθ ≈ (L(θ + ε) - L(θ - ε)) / (2ε)

    只抽查解析梯度非零的元素，避免把 2.5 万个参数都算一遍。
    """
    lin1, lin2 = model.linear_layers()

    model.zero_grad()
    logits = model.forward(x)
    probs = softmax(logits)
    dlogits = probs[:]
    dlogits[y] -= 1.0
    model.backward(dlogits)

    print("\n梯度检查（数值差分 vs 你的反向传播，单样本）")
    print("只抽查解析梯度非零的元素：背景像素和死亡 ReLU 的梯度本来就是 0。")
    print(f"{'参数':<14}{'数值梯度':>16}{'解析梯度':>16}{'相对误差':>16}")

    worst = 0.0

    def report(name, numeric, analytic):
        nonlocal worst
        rel = abs(numeric - analytic) / max(1e-8, abs(numeric) + abs(analytic))
        worst = max(worst, rel)
        print(f"{name:<14}{numeric:>16.8f}{analytic:>16.8f}{rel:>16.3e}")

    def numeric_w(layer, i, j):
        old = layer.W[i][j]
        layer.W[i][j] = old + EPS
        loss_plus = loss_of_sample(model, x, y)
        layer.W[i][j] = old - EPS
        loss_minus = loss_of_sample(model, x, y)
        layer.W[i][j] = old
        return (loss_plus - loss_minus) / (2.0 * EPS)

    def numeric_b(layer, i):
        old = layer.b[i]
        layer.b[i] = old + EPS
        loss_plus = loss_of_sample(model, x, y)
        layer.b[i] = old - EPS
        loss_minus = loss_of_sample(model, x, y)
        layer.b[i] = old
        return (loss_plus - loss_minus) / (2.0 * EPS)

    def pick_w(layer):
        i = rng.next_int() % layer.n_out
        j = rng.next_int() % layer.n_in
        for _ in range(200):
            if layer.gradW[i][j] != 0.0:
                return i, j
            i = rng.next_int() % layer.n_out
            j = rng.next_int() % layer.n_in
        return i, j

    def pick_b(layer):
        i = rng.next_int() % layer.n_out
        for _ in range(200):
            if layer.gradb[i] != 0.0:
                return i
            i = rng.next_int() % layer.n_out
        return i

    for _ in range(5):
        i, j = pick_w(lin1)
        report(f"W1[{i}][{j}]", numeric_w(lin1, i, j), lin1.gradW[i][j])
    for _ in range(5):
        i = pick_b(lin1)
        report(f"b1[{i}]", numeric_b(lin1, i), lin1.gradb[i])
    for _ in range(5):
        i, j = pick_w(lin2)
        report(f"W2[{i}][{j}]", numeric_w(lin2, i, j), lin2.gradW[i][j])
    for _ in range(5):
        i = pick_b(lin2)
        report(f"b2[{i}]", numeric_b(lin2, i), lin2.gradb[i])

    ok = worst < 1e-4
    print(f"\n{'[OK] 梯度检查通过' if ok else '[FAIL] 梯度检查失败'}"
          f"（最大相对误差 {worst:.3e}）")

    model.zero_grad()
    return ok


# =========================
# 8. 训练循环
# =========================

def train(model, train_images, train_labels, test_images, test_labels):
    rng = RNG(SEED + 1)
    order = list(range(len(train_images)))

    for epoch in range(1, EPOCHS + 1):
        t0 = time.perf_counter()
        rng.shuffle(order)

        total_loss = 0.0
        total_samples = 0

        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]

            model.zero_grad()
            batch_loss = 0.0

            for idx in batch:
                x = train_images[idx]
                y = train_labels[idx]

                # 1. 前向
                logits = model.forward(x)
                probs = softmax(logits)

                # 2. 损失
                batch_loss += cross_entropy(probs, y)

                # TODO 3 · 误差信号
                # 目标：算出 dL/dlogits，这是反向传播的入口
                # 提示：dZ2[k] = p[k] - onehot(y)[k]
                #       也就是「复制一份 probs，然后把正确类别的位置减 1」
                # 形状：长度 10 的 list
                # 注意：不要直接改 probs，模型后面还要用；先复制
                # 参考：backprop_runtime_model.md 第 4 节
                raise NotImplementedError("TODO 3：实现误差信号 dZ2 = p - onehot(y)")

                # 3. 反向
                model.backward(dlogits)

            total_loss += batch_loss
            total_samples += len(batch)

            # 4. 更新：梯度取 batch 平均
            model.step(LEARNING_RATE / len(batch))

        test_acc = accuracy(model, test_images, test_labels)
        print(f"epoch {epoch:2d} | loss {total_loss / total_samples:.4f} "
              f"| test acc {test_acc:.2%} "
              f"| {time.perf_counter() - t0:.1f}s")


# =========================
# 9. 主函数
# =========================

def main():
    print("挖空版：填完 7 个 TODO 再跑")
    print(f"结构: 784 -> {HIDDEN} (ReLU) -> 10")
    print(f"训练样本: {TRAIN_SIZE} | 测试样本: {TEST_SIZE} "
          f"| batch: {BATCH_SIZE} | lr: {LEARNING_RATE}")

    train_images, train_labels, test_images, test_labels = load_data()
    model = MLP([784, HIDDEN, 10], RNG(SEED))
    print(f"参数数量: {model.count_params():,}")

    ok = gradient_check(model, train_images[0], train_labels[0], RNG(SEED + 7))
    if not ok:
        raise SystemExit("梯度检查失败，先修反向传播。")

    print("\n开始训练...")
    train(model, train_images, train_labels, test_images, test_labels)

    final_acc = accuracy(model, test_images, test_labels)
    print(f"\n最终测试准确率: {final_acc:.2%}")
    print("目标：接近 91.67%（和 01_ai_reference/pure/fc_mnist_pure.py 一致）")


if __name__ == "__main__":
    main()
