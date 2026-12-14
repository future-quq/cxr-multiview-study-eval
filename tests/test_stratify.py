"""迭代式多标签分层的性质测试（对比旧"按完整组合分组"的缺陷）。"""
import numpy as np

from src.stratify import iterative_stratify, iterative_kfold, iterative_train_val


def _imbalanced_y(seed=0):
    # 5 标签、200 样本；标签 0 常见、标签 4 极稀有（只有 2 个阳性）
    rng = np.random.RandomState(seed)
    y = (rng.rand(200, 5) < np.array([0.4, 0.25, 0.12, 0.08, 0.01])).astype(int)
    y[:, 4] = 0; y[3, 4] = 1; y[150, 4] = 1  # 恰好 2 个阳性
    return y


def test_folds_partition_full_set_disjoint():
    y = _imbalanced_y()
    fold_of = iterative_stratify(y, 5, seed=1)
    assert sorted(fold_of.tolist()) == sorted(np.arange(5).repeat(40).tolist())
    assert set(np.unique(fold_of)) == {0, 1, 2, 3, 4}


def test_rare_label_spread_across_folds():
    # 旧法里只出现 1~2 次的组合会整堆进训练集；迭代分层应把稀有标签摊到不同折
    y = _imbalanced_y()
    rare_pos = np.where(y[:, 4] == 1)[0]
    fold_of = iterative_stratify(y, 2, seed=2)
    assert fold_of[rare_pos[0]] != fold_of[rare_pos[1]]  # 两个稀有阳性落在不同折


def test_each_label_ratio_balanced_across_folds():
    y = _imbalanced_y()
    fold_of = iterative_stratify(y, 5, seed=3)
    global_rate = y.mean(0)
    for lab in range(4):  # 前 4 个标签各折阳性率应接近总体率
        rates = [y[fold_of == k, lab].mean() for k in range(5)]
        assert max(rates) - min(rates) < 0.2  # 宽松界，验证"明显优于随机堆一折"
        assert abs(np.mean(rates) - global_rate[lab]) < 0.05


def test_train_val_split_disjoint_and_ratio():
    y = _imbalanced_y()
    tr, va = iterative_train_val(y, val_ratio=0.2, seed=4)
    assert len(set(tr) & set(va)) == 0
    assert sorted(list(tr) + list(va)) == list(range(len(y)))
    assert 0.1 < len(va) / len(y) < 0.3  # 1/5 折≈0.2


def test_all_negative_rows_are_assigned():
    # 全 0 行（No Finding）不带任何标签，也必须被分完、不丢失、不残留未分配(-1)
    y = np.zeros((30, 3), int)
    fold_of = iterative_stratify(y, 3, seed=5)
    assert fold_of.size == 30 and (fold_of >= 0).all()
    assert all((fold_of == k).sum() > 0 for k in range(3))  # 各折都分到
