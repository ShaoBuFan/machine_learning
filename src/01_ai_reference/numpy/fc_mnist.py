"""
纯 NumPy 手写全连接图像识别网络（MNIST）

这个文件刻意不使用 PyTorch —— 把最基础的东西全部摊开写：
  1. 自己解析 MNIST 的 IDX 数据格式
  2. 手写 softmax + 交叉熵损失
  3. 手写 784 -> hidden -> 10 的全连接前向传播
  4. 手写反向传播（每个梯度都对应一条链式法则）
  5. 用数值梯度检查验证手推的解析梯度
  6. 手写 SGD / Adam 训练循环

运行：
    python src/01_ai_reference/numpy/fc_mnist.py
    python src/01_ai_reference/numpy/fc_mnist.py --epochs 10 --hidden 256 --optimizer sgd --lr 0.1
    python src/01_ai_reference/numpy/fc_mnist.py --gradcheck-only
"""

import argparse
import gzip
import struct
import time
from pathlib import Path

import numpy as np

# 本文件位于 machine_learning/src/01_ai_reference/numpy/，数据在仓库根目录的 data/MNIST/raw
RAW_DIR = Path(__file__).resolve().parents[3] / "data" / "MNIST" / "raw"


# =========================
# 1. 数据加载：自己解析 IDX 格式
# =========================

def read_idx(path):
    """读取 IDX 文件。

    IDX 格式很简单：
      图像：magic(4字节) + 数量(4) + 行(4) + 列(4) + uint8 数据
      标签：magic(4字节) + 数量(4) + uint8 数据
    magic 的最低字节表示后面跟着几个维度，所以可以通用地解析。
    """
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        magic = struct.unpack(">I", f.read(4))[0]
        ndim = magic & 0xFF
        dims = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(dims)


def _idx_path(stem):
    """优先用解压后的原始文件，没有再读 .gz。"""
    for name in (stem, stem + ".gz"):
        p = RAW_DIR / name
        if p.exists():
            return p
    raise FileNotFoundError(
        f"找不到 {RAW_DIR / stem}，请确认 MNIST 数据已经放到 {RAW_DIR}"
    )


def load_mnist():
    """加载并展平 MNIST，像素归一化到 [0, 1]。"""
    X_train = read_idx(_idx_path("train-images-idx3-ubyte"))
    y_train = read_idx(_idx_path("train-labels-idx1-ubyte"))
    X_test = read_idx(_idx_path("t10k-images-idx3-ubyte"))
    y_test = read_idx(_idx_path("t10k-labels-idx1-ubyte"))

    X_train = X_train.reshape(-1, 784).astype(np.float32) / 255.0
    X_test = X_test.reshape(-1, 784).astype(np.float32) / 255.0
    y_train = y_train.astype(np.int64)
    y_test = y_test.astype(np.int64)

    print(f"训练集: {X_train.shape}, 测试集: {X_test.shape}")
    return X_train, y_train, X_test, y_test


# =========================
# 2. 参数初始化
# =========================

def init_params(in_dim=784, hidden=128, out_dim=10, seed=0):
    """He 初始化：ReLU 前面的层用 sqrt(2 / fan_in)，让激活值方差保持稳定。"""
    rng = np.random.default_rng(seed)
    return {
        "W1": (rng.standard_normal((in_dim, hidden)) * np.sqrt(2.0 / in_dim)).astype(np.float32),
        "b1": np.zeros(hidden, dtype=np.float32),
        "W2": (rng.standard_normal((hidden, out_dim)) * np.sqrt(2.0 / hidden)).astype(np.float32),
        "b2": np.zeros(out_dim, dtype=np.float32),
    }


# =========================
# 3. 前向传播 + 损失
# =========================

def softmax(logits):
    """逐行 softmax。

    先减去每行最大值再取 exp，防止 exp(大数) 溢出。
    数学上 softmax(z) == softmax(z - c)，因为分子分母同乘 e^{-c}。

        p_{i,k} = exp(z_{i,k} - max_i) / sum_j exp(z_{i,j} - max_i)
    """
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def forward(params, x):
    """前向传播，同时缓存反向传播要用的中间结果。

        z1 = x  @ W1 + b1      (N, hidden)
        a1 = relu(z1)          (N, hidden)
        z2 = a1 @ W2 + b2      (N, 10)      <- logits
        p  = softmax(z2)       (N, 10)
    """
    z1 = x @ params["W1"] + params["b1"]
    a1 = np.maximum(z1, 0.0)
    logits = a1 @ params["W2"] + params["b2"]
    probs = softmax(logits)
    return {"x": x, "z1": z1, "a1": a1, "logits": logits, "probs": probs}


def cross_entropy(probs, y):
    """交叉熵损失：

        L = -1/N * sum_i log p_{i, y_i}

    只取每个样本正确类别的概率，取 log 再平均。
    """
    n = probs.shape[0]
    correct = probs[np.arange(n), y]
    return float(-np.mean(np.log(correct + 1e-12)))


# =========================
# 4. 反向传播（核心）
# =========================

def backward(params, cache, y):
    """反向传播。记号：dZ 表示 dL/dZ，L 是标量损失。

    1) softmax + 交叉熵 对 logits 的梯度有一个很漂亮的合并结果：

           dZ2 = (p - onehot(y)) / N

       推导：L = -1/N * sum_i log p_{i,y_i}，而
             dL/dz_{i,k} = p_{i,k} - 1[k == y_i]
       再除以 N 得到批平均。这就是为什么分类网络最后通常
       把 softmax 和交叉熵放在一起实现。

    2) z2 = a1 @ W2 + b2：

           dW2 = a1^T @ dZ2
           db2 = sum_i dZ2[i]
           dA1 = dZ2 @ W2^T

    3) a1 = relu(z1)：

           dZ1 = dA1 * (z1 > 0)

       ReLU 的导数在 z1 > 0 时为 1，否则为 0。

    4) z1 = x @ W1 + b1：

           dW1 = x^T @ dZ1
           db1 = sum_i dZ1[i]
    """
    x = cache["x"]
    z1 = cache["z1"]
    a1 = cache["a1"]
    probs = cache["probs"]
    n = x.shape[0]

    # (1) softmax + 交叉熵的合并梯度：(p - onehot) / N
    dlogits = probs.copy()
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n

    # (2) 输出层 z2 = a1 @ W2 + b2
    dW2 = a1.T @ dlogits
    db2 = dlogits.sum(axis=0)
    da1 = dlogits @ params["W2"].T

    # (3) ReLU：只让 z1 > 0 的位置把梯度传回去
    dz1 = da1 * (z1 > 0)

    # (4) 隐藏层 z1 = x @ W1 + b1
    dW1 = x.T @ dz1
    db1 = dz1.sum(axis=0)

    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


# =========================
# 5. 数值梯度检查：验证手推的反向传播
# =========================

def gradient_check(params, X, y, num_checks=5, eps=1e-6, seed=0):
    """用中心差分验证解析梯度：

        dL/dθ ≈ (L(θ + ε) - L(θ - ε)) / (2ε)

    用 float64 和少量样本，差分才足够精确。
    每个参数矩阵只抽查几个元素，避免 10 万个参数全算一遍。
    """
    rng = np.random.default_rng(seed)
    p64 = {k: v.astype(np.float64) for k, v in params.items()}
    X64 = X.astype(np.float64)

    cache = forward(p64, X64)
    grads = backward(p64, cache, y)

    print(f"\ngradient check（{X64.shape[0]} 个样本，eps={eps:g}）")
    print(f"{'参数':<6}{'形状':<14}{'最大相对误差':<16}{'数值梯度':<18}{'解析梯度'}")

    worst = 0.0
    for name in ("W1", "b1", "W2", "b2"):
        flat = p64[name].reshape(-1)  # 连续数组的 reshape 是视图，改它就是改参数
        idx = rng.choice(flat.size, size=min(num_checks, flat.size), replace=False)

        max_rel = 0.0
        num_val = ana_val = 0.0
        for j in idx:
            old = flat[j]

            flat[j] = old + eps
            loss_plus = cross_entropy(forward(p64, X64)["probs"], y)

            flat[j] = old - eps
            loss_minus = cross_entropy(forward(p64, X64)["probs"], y)

            flat[j] = old  # 还原

            numeric = (loss_plus - loss_minus) / (2 * eps)
            analytic = grads[name].reshape(-1)[j]
            rel = abs(numeric - analytic) / max(1e-8, abs(numeric) + abs(analytic))

            if rel > max_rel:
                max_rel = rel
                num_val, ana_val = numeric, analytic

        worst = max(worst, max_rel)
        print(f"{name:<6}{str(p64[name].shape):<14}{max_rel:<16.3e}{num_val:<18.8f}{ana_val:.8f}")

    ok = worst < 1e-4
    print(f"{'[OK] 梯度检查通过' if ok else '[FAIL] 梯度检查失败'}"
          f"（最大相对误差 {worst:.3e}）\n")
    return ok


# =========================
# 6. 优化器
# =========================

def sgd(params, grads, lr):
    """最朴素的随机梯度下降：θ <- θ - lr * dL/dθ"""
    for k in params:
        params[k] -= lr * grads[k]


def adam_init(params):
    m = {k: np.zeros_like(v) for k, v in params.items()}  # 一阶矩（动量）
    v = {k: np.zeros_like(v) for k, v in params.items()}  # 二阶矩
    return m, v


def adam(params, grads, m, v, t, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    """Adam：对每个参数自适应调整步长。

        m = β1*m + (1-β1)*g
        v = β2*v + (1-β2)*g^2
        m_hat = m / (1-β1^t)     <- 偏差修正
        v_hat = v / (1-β2^t)
        θ -= lr * m_hat / (sqrt(v_hat) + eps)
    """
    for k in params:
        m[k] = beta1 * m[k] + (1 - beta1) * grads[k]
        v[k] = beta2 * v[k] + (1 - beta2) * grads[k] ** 2
        m_hat = m[k] / (1 - beta1 ** t)
        v_hat = v[k] / (1 - beta2 ** t)
        params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)


# =========================
# 7. 评估与训练
# =========================

def accuracy(params, X, y, batch_size=1000):
    correct = 0
    for start in range(0, X.shape[0], batch_size):
        xb = X[start:start + batch_size]
        yb = y[start:start + batch_size]
        pred = np.argmax(forward(params, xb)["logits"], axis=1)
        correct += int((pred == yb).sum())
    return correct / X.shape[0]


def train(args):
    X_train, y_train, X_test, y_test = load_mnist()
    params = init_params(hidden=args.hidden, seed=args.seed)

    # 先验证反向传播的数学是对的，再开始训练（可用 --no-gradcheck 跳过）
    if not args.no_gradcheck:
        ok = gradient_check(params, X_train[:64], y_train[:64], seed=args.seed)
        if not ok:
            raise SystemExit("梯度检查失败，请先修好反向传播再训练。")
        if args.gradcheck_only:
            return

    lr = args.lr if args.lr is not None else (1e-3 if args.optimizer == "adam" else 0.1)
    m, v = adam_init(params)
    step = 0
    rng = np.random.default_rng(args.seed)

    print(f"模型: 784 -> {args.hidden} (ReLU) -> 10 | "
          f"优化器: {args.optimizer} | lr: {lr} | batch: {args.batch_size}")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        perm = rng.permutation(len(X_train))  # 每个 epoch 重新打乱
        total_loss = 0.0
        num_batches = 0

        for start in range(0, len(X_train), args.batch_size):
            idx = perm[start:start + args.batch_size]
            xb, yb = X_train[idx], y_train[idx]

            # 1) 前向
            cache = forward(params, xb)
            loss = cross_entropy(cache["probs"], yb)

            # 2) 反向
            grads = backward(params, cache, yb)

            # 3) 更新参数
            if args.optimizer == "adam":
                step += 1
                adam(params, grads, m, v, step, lr)
            else:
                sgd(params, grads, lr)

            total_loss += loss
            num_batches += 1

        test_acc = accuracy(params, X_test, y_test)
        print(f"epoch {epoch:2d} | train loss {total_loss / num_batches:.4f} "
              f"| test acc {test_acc:.4%} | {time.time() - t0:.1f}s")

    print(f"\n最终测试准确率: {accuracy(params, X_test, y_test):.4%}")


def main():
    parser = argparse.ArgumentParser(description="纯 NumPy 手写全连接网络识别 MNIST")
    parser.add_argument("--hidden", type=int, default=128, help="隐藏层宽度")
    parser.add_argument("--epochs", type=int, default=5, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=None,
                        help="学习率（默认 adam=1e-3, sgd=0.1）")
    parser.add_argument("--optimizer", choices=["sgd", "adam"], default="adam")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-gradcheck", action="store_true", help="跳过梯度检查")
    parser.add_argument("--gradcheck-only", action="store_true", help="只做梯度检查")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
