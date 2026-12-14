"""Cross-validation splitters for GeoTabBench: Random CV and Spatial Block CV."""
from __future__ import annotations
import numpy as np
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold, StratifiedKFold


def make_random_folds(
    y: np.ndarray,
    task_type: str,
    n_splits: int = 5,
    random_state: int = 42,
) -> np.ndarray:
    """Return integer fold assignment array of shape (n_samples,) in [0, n_splits-1]."""
    n = len(y)
    folds = np.zeros(n, dtype=np.int32)
    if task_type in ("binary", "multiclass"):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        for k, (_, val_idx) in enumerate(skf.split(np.zeros(n), y)):
            folds[val_idx] = k
    else:
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        for k, (_, val_idx) in enumerate(kf.split(np.zeros(n))):
            folds[val_idx] = k
    return folds


def make_spatial_block_folds(
    coords: np.ndarray,
    y: np.ndarray,
    task_type: str,
    n_splits: int = 5,
    n_blocks: int | None = None,
    random_state: int = 42,
) -> np.ndarray:
    """
    Create contiguous spatial block CV folds via K-Means Voronoi blocks on projected
    coordinates, followed by greedy size- and class-balanced assignment of blocks to folds.

    Ensures:
      1. Spatial contiguity within blocks (preventing nearest-neighbor spatial leakage).
      2. Balanced fold sizes across the K folds.
      3. For classification, every fold contains every class (critical for AUC/LogLoss).
    """
    n = len(y)
    coords = np.asarray(coords, dtype=np.float64)
    # Standardize coords only for balanced KMeans aspect ratio
    c_std = coords.std(axis=0)
    c_std[c_std < 1e-12] = 1.0
    coords_norm = (coords - coords.mean(axis=0)) / c_std

    if n_blocks is None:
        # Target 20-25 contiguous spatial blocks when N allows, fewer for very small N
        if n >= 1000:
            n_blocks = 25
        elif n >= 400:
            n_blocks = 15
        elif n >= 200:
            n_blocks = 10
        else:
            n_blocks = n_splits

    n_blocks = max(n_splits, min(n_blocks, n // 5))
    km = KMeans(n_clusters=n_blocks, n_init=10, random_state=random_state)
    block_ids = km.fit_predict(coords_norm)

    # Compute block statistics
    unique_blocks = np.unique(block_ids)
    block_indices = {b: np.where(block_ids == b)[0] for b in unique_blocks}

    if task_type in ("binary", "multiclass"):
        classes = np.unique(y)
        n_classes = len(classes)
        class_to_idx = {c: i for i, c in enumerate(classes)}
        y_idx = np.array([class_to_idx[v] for v in y], dtype=np.int32)
        global_counts = np.bincount(y_idx, minlength=n_classes).astype(np.float64)
        target_fold_counts = global_counts / n_splits

        # Sort blocks descending by size (and rarity weight) for greedy bin-packing
        block_class_counts = {
            b: np.bincount(y_idx[idxs], minlength=n_classes).astype(np.float64)
            for b, idxs in block_indices.items()
        }
        sorted_blocks = sorted(
            unique_blocks,
            key=lambda b: (len(block_indices[b]), np.count_nonzero(block_class_counts[b])),
            reverse=True,
        )

        fold_class_counts = np.zeros((n_splits, n_classes), dtype=np.float64)
        block_to_fold = {}
        for b in sorted_blocks:
            bc = block_class_counts[b]
            best_fold = 0
            best_delta = np.inf
            for f in range(n_splits):
                cur = fold_class_counts[f]
                cand = cur + bc
                # Incremental increase in sum-of-squares across folds (equivalent to minimizing total L2 imbalance)
                cur_err = np.sum(((cur - target_fold_counts) / np.maximum(target_fold_counts, 1.0)) ** 2)
                cand_err = np.sum(((cand - target_fold_counts) / np.maximum(target_fold_counts, 1.0)) ** 2)
                # Strongly reward filling folds that currently have 0 of a class present in this block
                bonus = -1.5 * np.sum((cur == 0) & (bc > 0))
                delta = (cand_err - cur_err) + bonus
                if delta < best_delta:
                    best_delta = delta
                    best_fold = f
            block_to_fold[b] = best_fold
            fold_class_counts[best_fold] += bc

        folds = np.array([block_to_fold[b] for b in block_ids], dtype=np.int32)

        # Safety check: if any fold is missing a class (rare edge case with extreme spatial segregation),
        # retry with finer blocks up to 45
        if np.any(fold_class_counts == 0) and n_blocks < min(45, n // 3):
            return make_spatial_block_folds(
                coords, y, task_type, n_splits=n_splits,
                n_blocks=min(n_blocks + 10, n // 3),
                random_state=random_state + 1,
            )
        return folds

    else:
        # Regression: LPT balanced assignment minimizing total size imbalance + target-mean divergence
        y_f = np.asarray(y, dtype=np.float64)
        global_mean = float(np.mean(y_f))
        y_std = max(float(np.std(y_f)), 1e-8)
        target_size = n / n_splits
        sorted_blocks = sorted(unique_blocks, key=lambda b: len(block_indices[b]), reverse=True)
        fold_sizes = np.zeros(n_splits, dtype=np.float64)
        fold_ysum = np.zeros(n_splits, dtype=np.float64)
        block_to_fold = {}
        for b in sorted_blocks:
            idxs = block_indices[b]
            bsz = len(idxs)
            bysum = float(np.sum(y_f[idxs]))
            best_fold = 0
            best_delta = np.inf
            for f in range(n_splits):
                cur_sz = fold_sizes[f]
                new_sz = cur_sz + bsz
                # Incremental squared-load change (prefers least-loaded folds)
                sz_delta = ((new_sz - target_size) ** 2 - (cur_sz - target_size) ** 2) / (target_size ** 2)
                new_mean = (fold_ysum[f] + bysum) / max(new_sz, 1.0)
                mean_pen = 0.05 * ((new_mean - global_mean) / y_std) ** 2
                delta = sz_delta + mean_pen
                if delta < best_delta:
                    best_delta = delta
                    best_fold = f
            block_to_fold[b] = best_fold
            fold_sizes[best_fold] += bsz
            fold_ysum[best_fold] += bysum
        return np.array([block_to_fold[b] for b in block_ids], dtype=np.int32)


def iter_folds(folds: np.ndarray, n_splits: int = 5):
    """Yield (train_idx, val_idx) pairs from precomputed integer fold vector."""
    for k in range(n_splits):
        val_mask = folds == k
        train_idx = np.where(~val_mask)[0]
        val_idx = np.where(val_mask)[0]
        yield k, train_idx, val_idx
