"""
纯 Python 手写全连接网络：全连接层、ReLU、softmax、交叉熵、反向传播

依赖：无第三方包。只 import 标准库的 math / os / time。
      向量 = list，矩阵 = list[list]，所有乘加都用循环写出来，没有 numpy。

============================================================
一、网络定义（先看数学，再看代码）
============================================================

输入一张 28×28 的图，展平成 x ∈ R^784。

    隐藏层： z1 = W1 x + b1        W1: 32×784, b1: 32
    激活：   a1 = ReLU(z1)         ReLU(v) = max(0, v)
    输出层： z2 = W2 a1 + b2       W2: 10×32,  b2: 10
    概率：   p  = softmax(z2)
    损失：   L  = -log p[y]        y 是真实类别

softmax 的数值稳定写法（减最大值不改变结果）：

    p_k = exp(z_k - max(z)) / Σ_j exp(z_j - max(z))

============================================================
二、反向传播（链式法则）
============================================================

对单个样本：

    dL/dz2 = p - onehot(y)          # softmax + 交叉熵合并后的结果
    dW2    = (dL/dz2) a1^T          # 外积，形状 10×32
    db2    = dL/dz2                 # 形状 10
    dA1    = W2^T (dL/dz2)          # 形状 32
    dZ1    = dA1 ⊙ 1[z1 > 0]        # ReLU 的导数，逐元素乘
    dW1    = dZ1 x^T                # 外积，形状 32×784
    db1    = dZ1                    # 形状 32

batch 训练时，把 B 个样本的梯度取平均：

    dW = (1/B) Σ_i dW_i

SGD 更新：

    W <- W - lr * dW
    b <- b - lr * db

============================================================
三、为什么 dL/dz2 = p - onehot(y)
============================================================

    L = -log p_y
    ∂L/∂z_k = p_k - 1[k == y]

完整推导：

    p_k = e^{z_k} / Σ_j e^{z_j}
    ∂p_k/∂z_j = p_k (1[k == j] - p_j)          # softmax 的 Jacobian

    L = -log p_y
    ∂L/∂z_j = -(1/p_y) * ∂p_y/∂z_j
            = -(1/p_y) * p_y (1[y == j] - p_j)
            = p_j - 1[y == j]

所以误差信号就是“预测概率减去 onehot 标签”，再除以 batch 大小。

============================================================
四、如何运行
============================================================

    python src/01_ai_reference/pure/fc_mnist_pure.py

默认参数在下面的“超参数”里。纯 Python 比较慢，
嫌慢就把 TRAIN_SIZE 改成 500、EPOCHS 改成 2。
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
# 1. 只用 list 的随机数
# =========================

class RNG:
    """线性同余发生器（LCG）。

    只为权重初始化和打乱数据，教学质量足够，不是密码学随机。
    不用 random 包，是为了让“随机”也完全看得见。
    """

    def __init__(self, seed):
        self.state = seed & 0x7FFFFFFF

    def next_int(self):
        self.state = (1103515245 * self.state + 12345) & 0x7FFFFFFF
        return self.state

    def uniform(self, lo, hi):
        return lo + (hi - lo) * (self.next_int() / 0x7FFFFFFF)

    def shuffle(self, items):
        # Fisher-Yates 洗牌
        for i in range(len(items) - 1, 0, -1):
            j = self.next_int() % (i + 1)
            items[i], items[j] = items[j], items[i]


# =========================
# 2. 基础线性代数：点积、矩阵乘向量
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
    """p_k = exp(z_k) / Σ_j exp(z_j)，先减最大值防止 exp 溢出。

    softmax(z) == softmax(z - max(z))，因为分子分母同乘 e^{-max(z)}。
    """
    m = max(logits)
    exps = [math.exp(z - m) for z in logits]
    s = sum(exps)
    return [e / s for e in exps]


def cross_entropy(probs, y):
    """交叉熵：L = -log p[y]"""
    p = probs[y]
    if p < 1e-12:
        p = 1e-12
    return -math.log(p)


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
        # 这里用空列表占位，Pylance 才能确定它是 list 而不是 None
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
            if dzi != 0.0:
                self.gradb[i] += dzi

            rowW = self.W[i]
            rowG = self.gradW[i]
            for j in range(self.n_in):
                # dW[i][j] += dz[i] * x[j]
                rowG[j] += dzi * x[j]
                # dx[j] += W[i][j] * dz[i]
                dx[j] += dzi * rowW[j]

        return dx

    def zero_grad(self):
        for i in range(self.n_out):
            self.gradb[i] = 0.0
            row = self.gradW[i]
            for j in range(self.n_in):
                row[j] = 0.0

    def step(self, lr):
        """SGD：W <- W - lr * dW，b <- b - lr * db"""
        for i in range(self.n_out):
            self.b[i] -= lr * self.gradb[i]
            rowW = self.W[i]
            rowG = self.gradW[i]
            for j in range(self.n_in):
                rowW[j] -= lr * rowG[j]


class ReLU:
    """ReLU 层：forward 缓存 z，backward 用 z > 0 当开关。"""

    def __init__(self):
        # forward 时缓存 z，backward 用它判断 z > 0
        self.z = []

    def forward(self, z):
        self.z = z
        return [v if v > 0.0 else 0.0 for v in z]

    def backward(self, da):
        if len(self.z) != len(da):
            raise RuntimeError("ReLU.backward() 必须在 forward() 之后调用")
        # dZ1 = dA1 ⊙ 1[z1 > 0]
        return [d if z > 0.0 else 0.0 for d, z in zip(da, self.z)]


# =========================
# 5. 两层 MLP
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
# 6. 读取 MNIST（自己解析 idx，不用第三方库）
# =========================

def read_idx_images(path, limit):
    """读取 idx3-ubyte 图像文件，只读前 limit 张，返回 list[list[float]]。

    IDX 格式：
      4 字节 magic | 4 字节数量 | 4 字节行 | 4 字节列 | uint8 数据
    """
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
    raw_dir = Path(__file__).resolve().parents[3] / "data" / "MNIST" / "raw"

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
# 7. 预测、评估、梯度检查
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
    """用中心差分验证手推的反向传播。

    对某个参数 θ：
        dL/dθ ≈ (L(θ + ε) - L(θ - ε)) / (2ε)

    只抽查每个参数矩阵里的几个元素，避免把 2.5 万个参数都算一遍。
    """
    lin1, lin2 = model.linear_layers()

    # 先算一次解析梯度（单样本，不取平均）
    model.zero_grad()
    logits = model.forward(x)
    probs = softmax(logits)
    dlogits = probs[:]
    dlogits[y] -= 1.0
    model.backward(dlogits)

    print("\n梯度检查（数值差分 vs 反向传播，单样本）")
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
        """随机挑一个解析梯度非零的权重下标。"""
        i = rng.next_int() % layer.n_out
        j = rng.next_int() % layer.n_in
        for _ in range(200):
            if layer.gradW[i][j] != 0.0:
                return i, j
            i = rng.next_int() % layer.n_out
            j = rng.next_int() % layer.n_in
        return i, j

    def pick_b(layer):
        """随机挑一个解析梯度非零的偏置下标。"""
        i = rng.next_int() % layer.n_out
        for _ in range(200):
            if layer.gradb[i] != 0.0:
                return i
            i = rng.next_int() % layer.n_out
        return i

    # W1: 抽查 5 个元素
    for _ in range(5):
        i, j = pick_w(lin1)
        report(f"W1[{i}][{j}]", numeric_w(lin1, i, j), lin1.gradW[i][j])

    # b1: 抽查 5 个
    for _ in range(5):
        i = pick_b(lin1)
        report(f"b1[{i}]", numeric_b(lin1, i), lin1.gradb[i])

    # W2: 抽查 5 个
    for _ in range(5):
        i, j = pick_w(lin2)
        report(f"W2[{i}][{j}]", numeric_w(lin2, i, j), lin2.gradW[i][j])

    # b2: 抽查 5 个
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

            # 每个 batch 先清空梯度，再累加 B 个样本的梯度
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

                # 3. 反向：dL/dz2 = p - onehot(y)
                dlogits = probs[:]
                dlogits[y] -= 1.0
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
    print("纯 Python 全连接网络（无 numpy / 无 torch）")
    print(f"结构: 784 -> {HIDDEN} (ReLU) -> 10")
    print(f"训练样本: {TRAIN_SIZE} | 测试样本: {TEST_SIZE} "
          f"| batch: {BATCH_SIZE} | lr: {LEARNING_RATE}")

    train_images, train_labels, test_images, test_labels = load_data()

    counts = [0] * 10
    for y in train_labels:
        counts[y] += 1
    print(f"训练集类别分布: {counts}")

    model = MLP([784, HIDDEN, 10], RNG(SEED))
    n_params = model.count_params()
    print(f"参数数量: {n_params:,}")

    # 先验证反向传播的数学是对的，再开始训练
    ok = gradient_check(model, train_images[0], train_labels[0], RNG(SEED + 7))
    if not ok:
        raise SystemExit("梯度检查失败，请先检查反向传播。")

    print("\n开始训练（纯 Python，会比较慢）...")
    train(model, train_images, train_labels, test_images, test_labels)

    final_acc = accuracy(model, test_images, test_labels)
    print(f"\n最终测试准确率: {final_acc:.2%}")

    # 看一个预测例子
    logits = model.forward(test_images[0])
    probs = softmax(logits)
    print(f"测试样本 0：真值 {test_labels[0]}，预测 {predict(model, test_images[0])}，"
          f"p(真值)={probs[test_labels[0]]:.4f}")


if __name__ == "__main__":
    main()
