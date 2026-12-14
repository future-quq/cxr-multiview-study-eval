"""迭代式多标签分层（Iterative Stratification, Sechidis et al. 2011 / Szymański 2017）。

按"完整 0/1 标签组合"分组时，多标签组合空间巨大，大量组合只出现 1 次，
无法保证每个*标签*（而非组合）在各折比例一致，罕见标签会整堆落进同一折。

这里用经典贪心迭代分层：每次优先分配"剩余阳性样本最少"的标签，把它的样本放进
该标签当前最欠配、且总样本数最少的折。于是：
  1) 各折互不重叠、并集为全集；
  2) 每个标签在各折的阳性比例都尽量接近其总体比例（这是多标签分层真正要的性质）；
  3) 只有 1~2 个阳性样本的稀有标签也会被尽量摊开，而不是全部进训练集。

纯 numpy 实现，不引入 skmultilearn 等额外依赖。
"""
import numpy as np


def iterative_stratify(Y, n_splits, seed=42):
    """返回长度 N 的 fold 编号数组（每个样本分到第几折）。"""
    Y = np.asarray(Y)
    if Y.ndim != 2:
        raise ValueError("iterative_stratify 需要二维 0/1 标签矩阵 Y (N,L)")
    n, n_lab = Y.shape
    assert n_splits >= 2, "n_splits 至少为 2"
    rng = np.random.RandomState(seed)

    samples_of_label = [set(np.where(Y[:, l] == 1)[0].tolist()) for l in range(n_lab)]
    fold_of = np.full(n, -1, dtype=int)
    fold_size = np.zeros(n_splits, dtype=int)
    fold_label = np.zeros((n_splits, n_lab), dtype=int)
    remaining = np.ones(n, dtype=bool)
    active = [l for l in range(n_lab) if len(samples_of_label[l]) > 0]

    while remaining.any():
        # 动态选出"剩余未分配阳性样本最少"的标签（最稀缺的先分）
        rarest, rarest_cnt = None, None
        for l in active:
            cnt = int(sum(remaining[i] for i in samples_of_label[l]))
            if cnt == 0:
                continue
            if rarest_cnt is None or cnt < rarest_cnt or (
                    cnt == rarest_cnt and rng.rand() < 0.5):
                rarest, rarest_cnt = l, cnt
        if rarest is None:
            # 不带任何阳性标签的行（如 No Finding）：按折大小均衡摊开
            rest = np.where(remaining)[0]; rng.shuffle(rest)
            for i in rest:
                j = int(np.argmin(fold_size))
                fold_of[i] = j; fold_size[j] += 1; remaining[i] = False
            break

        pool = [i for i in samples_of_label[rarest] if remaining[i]]
        rng.shuffle(pool)
        for i in pool:
            # 该标签在折里计数最少 -> 平局看折总样本数 -> 再平局随机
            best, best_key = None, None
            for j in range(n_splits):
                key = (int(fold_label[j, rarest]), int(fold_size[j]), rng.rand())
                if best_key is None or key < best_key:
                    best, best_key = j, key
            fold_of[i] = best
            fold_size[best] += 1
            fold_label[best] += (Y[i] == 1).astype(int)
            remaining[i] = False
    return fold_of


def iterative_kfold(Y, n_splits=5, seed=42):
    """返回 [(train_idx, val_idx), ...]，各折验证集互不重叠、并集为全集。"""
    Y = np.asarray(Y)
    fold_of = iterative_stratify(Y, n_splits, seed)
    out = []
    for k in range(n_splits):
        val_idx = np.where(fold_of == k)[0]
        train_idx = np.where(fold_of != k)[0]
        out.append((train_idx, val_idx))
    return out


def iterative_train_val(Y, val_ratio=0.15, seed=42):
    """返回 (train_idx, val_idx)。用 n≈1/val_ratio 折迭代分层后取一折做验证，

    因此验证集比例约为 val_ratio，且每个标签在两侧比例接近。"""
    n_splits = max(2, int(round(1.0 / val_ratio)))
    train_idx, val_idx = iterative_kfold(Y, n_splits, seed)[0]
    return train_idx, val_idx
