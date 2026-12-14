"""
Predictive accuracy and spatial diagnostic evaluation metrics for GeoTabBench.

Implements:
  - Standard regression metrics: R2, RMSE, MAE, MedAE, nRMSE
  - Standard classification metrics: ROC-AUC (binary / OvR macro), LogLoss, Macro-F1, Balanced Accuracy
  - Spatial diagnostic metrics (regression):
      1. Residual Moran's I & attenuation
      2. DSI (Degree of Spatial Interpretability; Liu, Song & Yi, 2026, IJGIS)
      3. DG  (Degree of Geocomplexity; Liu, Song, Yi & Zhang, 2026, GIScience & Remote Sensing)
      4. SIE (Spatial Information Explained; Song, 2026, ISPRS JPRS)
"""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.metrics import (
    r2_score,
    root_mean_squared_error,
    mean_absolute_error,
    median_absolute_error,
    roc_auc_score,
    log_loss,
    f1_score,
    balanced_accuracy_score,
    accuracy_score,
)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_pred = np.nan_to_num(y_pred, nan=float(np.mean(y_true)), posinf=float(np.max(y_true)), neginf=float(np.min(y_true)))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    std_y = float(np.std(y_true))
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": rmse,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "medae": float(median_absolute_error(y_true, y_pred)),
        "nrmse": rmse / std_y if std_y > 1e-12 else np.nan,
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    task_type: str,
    n_classes: int | None = None,
) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if y_prob.ndim == 1:
        y_prob = np.column_stack([1.0 - y_prob, y_prob])
    if n_classes is None:
        n_classes = y_prob.shape[1]

    # Clean & renormalize probabilities
    y_prob = np.nan_to_num(y_prob, nan=1.0 / n_classes, posinf=1.0, neginf=0.0)
    y_prob = np.clip(y_prob, 1e-7, 1.0 - 1e-7)
    y_prob = y_prob / y_prob.sum(axis=1, keepdims=True)
    y_pred = np.argmax(y_prob, axis=1)

    labels = list(range(n_classes))
    ll = float(log_loss(y_true, y_prob, labels=labels))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    acc = float(accuracy_score(y_true, y_pred))

    try:
        if task_type == "binary" or n_classes == 2:
            auc = float(roc_auc_score(y_true, y_prob[:, 1]))
        else:
            auc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro", labels=labels))
    except Exception:
        auc = np.nan

    return {
        "roc_auc": auc,
        "log_loss": ll,
        "macro_f1": f1,
        "balanced_acc": bacc,
        "accuracy": acc,
    }


def _build_knn_weights(coords: np.ndarray, k: int = 8, row_standardize: bool = True) -> sparse.csr_matrix:
    """Build k-NN spatial weight matrix W (excluding self)."""
    n = len(coords)
    k_eff = max(1, min(k, n - 1))
    tree = cKDTree(coords)
    _, idxs = tree.query(coords, k=k_eff + 1)
    # Drop self (first neighbor if self, else last)
    rows = np.repeat(np.arange(n), k_eff)
    cols = idxs[:, 1 : k_eff + 1].ravel()
    data = np.full(len(rows), 1.0 / k_eff if row_standardize else 1.0, dtype=np.float64)
    return sparse.csr_matrix((data, (rows, cols)), shape=(n, n))


def compute_morans_i(values: np.ndarray, W: sparse.csr_matrix) -> float:
    """Fast vectorized global Moran's I using sparse spatial weights W."""
    v = np.asarray(values, dtype=np.float64)
    z = v - np.mean(v)
    denom = float(np.dot(z, z))
    if denom < 1e-15:
        return 0.0
    s0 = float(W.sum())
    if s0 < 1e-15:
        return 0.0
    num = float(z @ (W @ z))
    return (len(v) / s0) * (num / denom)


def compute_geodetector_q(values: np.ndarray, strata: np.ndarray) -> float:
    """Wang's GeoDetector spatial stratified heterogeneity q-statistic."""
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    var_tot = float(np.var(v))
    if var_tot < 1e-15:
        return 0.0
    ssw = 0.0
    for s in np.unique(strata):
        sub = v[strata == s]
        if len(sub) > 1:
            ssw += len(sub) * float(np.var(sub))
    q = 1.0 - ssw / (n * var_tot)
    return float(np.clip(q, 0.0, 1.0))


def compute_local_geocomplexity(values: np.ndarray, W_bin: sparse.csr_matrix) -> np.ndarray:
    """
    Compute raw local spatial geocomplexity P_i following Zhang et al. (2023)
    and Liu, Song, Yi & Zhang (2026, GIScience & Remote Sensing, Eq. 1):

      P_i = -(1/m) * Z_i * sum_j W_ij Z_j
            -(1/m) * sum_j W_ij Z_j * (1/v_ij) * sum_k W_jk W_ik Z_k

    Note: Uses sparse matrix algebra for O(N * k^2) scalability.
    """
    v = np.asarray(values, dtype=np.float64)
    std = float(np.std(v))
    if std < 1e-15:
        return np.zeros(len(v), dtype=np.float64)
    z = (v - np.mean(v)) / std

    n = len(v)
    deg = np.asarray(W_bin.sum(axis=1)).ravel()
    deg = np.maximum(deg, 1.0)

    # Term 1: -(1/m) * Z_i * (W Z)_i
    wz = W_bin @ z
    term1 = -(z * wz) / deg

    # Term 2: -(1/m) * sum_j W_ij Z_j * (1/v_ij) * sum_k W_ik W_jk Z_k
    # For each i, let N(i) be its k neighbors; W_sub = W[N(i), :][:, N(i)] gives W_jk for k in N(i)
    W_csc = W_bin.tocsc()
    term2 = np.zeros(n, dtype=np.float64)
    indptr = W_bin.indptr
    indices = W_bin.indices
    for i in range(n):
        nbrs = indices[indptr[i] : indptr[i + 1]]
        m = len(nbrs)
        if m == 0:
            continue
        # Submatrix of adjacencies among neighbors of i: A[a, b] = W[nbrs[a], nbrs[b]]
        sub = W_bin[nbrs][:, nbrs]
        z_nbr = z[nbrs]
        v_ij = np.asarray(sub.sum(axis=1)).ravel()  # common neighbor counts
        sum_k = sub @ z_nbr
        valid = v_ij > 0
        if np.any(valid):
            contrib = np.sum(z_nbr[valid] * (sum_k[valid] / v_ij[valid]))
            term2[i] = -contrib / m

    return term1 + term2


def _discrete_mi_nats(x_bins: np.ndarray, s_bins: np.ndarray) -> float:
    """Empirical mutual information I(X; S) in nats from integer bin labels."""
    n = len(x_bins)
    if n == 0:
        return 0.0
    # Pair encoding
    max_s = int(s_bins.max()) + 1
    joint_code = x_bins.astype(np.int64) * max_s + s_bins.astype(np.int64)
    _, joint_counts = np.unique(joint_code, return_counts=True)
    _, x_counts = np.unique(x_bins, return_counts=True)
    _, s_counts = np.unique(s_bins, return_counts=True)

    # H(X) + H(S) - H(X, S)
    px = x_counts / n
    ps = s_counts / n
    pxs = joint_counts / n
    hx = -np.sum(px * np.log(px))
    hs = -np.sum(ps * np.log(ps))
    hxs = -np.sum(pxs * np.log(pxs))
    return float(max(0.0, hx + hs - hxs))


def _quantile_bin(values: np.ndarray, n_bins: int) -> np.ndarray:
    """Equal-frequency quantile discretization robust to ties."""
    v = np.asarray(values, dtype=np.float64)
    qs = np.linspace(0, 1, n_bins + 1)[1:-1]
    edges = np.unique(np.quantile(v, qs))
    return np.digitize(v, edges, right=False).astype(np.int32)


def compute_multiscale_sie(
    y_true: np.ndarray,
    residuals: np.ndarray,
    coords: np.ndarray,
    scales: tuple[int, ...] = (4, 6, 8, 10, 12),
    n_bins: int | None = None,
) -> dict[str, float]:
    """
    Compute Spatial Information Explained (SIE) following Song (2026, ISPRS JPRS):
      E_r = max(0, 1 - I_r(e; S) / I_r(Y; S))
      SIE = sum_k w_k * E_{r_k},  w_k = exp(I_{r_k}(Y; S)) / sum_j exp(I_{r_j}(Y; S))
    """
    n = len(y_true)
    if n_bins is None:
        n_bins = int(np.clip(np.floor(np.sqrt(n / 10.0)), 4, 10))
    y_b = _quantile_bin(y_true, n_bins)
    e_b = _quantile_bin(residuals, n_bins)

    u = coords[:, 0]
    v = coords[:, 1]
    u_min, u_max = float(u.min()), float(u.max())
    v_min, v_max = float(v.min()), float(v.max())
    u_span = max(u_max - u_min, 1e-12)
    v_span = max(v_max - v_min, 1e-12)

    valid_scales = [r for r in scales if r * r <= max(16, n // 3)]
    if not valid_scales:
        valid_scales = [4]

    mi_y_list = []
    e_r_list = []
    for r in valid_scales:
        ui = np.clip(np.floor((u - u_min) / u_span * r).astype(np.int32), 0, r - 1)
        vi = np.clip(np.floor((v - v_min) / v_span * r).astype(np.int32), 0, r - 1)
        s_cell = ui * r + vi
        mi_y = _discrete_mi_nats(y_b, s_cell)
        mi_e = _discrete_mi_nats(e_b, s_cell)
        if mi_y > 1e-12:
            er = max(0.0, 1.0 - mi_e / mi_y)
        else:
            er = 0.0
        mi_y_list.append(mi_y)
        e_r_list.append(er)

    mi_arr = np.array(mi_y_list, dtype=np.float64)
    er_arr = np.array(e_r_list, dtype=np.float64)
    # Stable softmax
    shifted = mi_arr - np.max(mi_arr)
    w = np.exp(shifted)
    w = w / np.sum(w)
    sie = float(np.sum(w * er_arr))
    return {
        "sie": sie,
        "sie_mi_y_mean": float(np.mean(mi_arr)),
    }


def compute_spatial_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    coords: np.ndarray,
    precomputed: dict | None = None,
) -> dict[str, float]:
    """
    Compute full suite of spatial diagnostic metrics on OOF regression predictions:
      - Residual Moran's I & relative attenuation (g_a)
      - DSI (g_a, g_h, h_min, h_prob, h_max)  [Liu, Song & Yi 2026, IJGIS]
      - DG  (mean/median attenuation of local geocomplexity) [Liu et al. 2026, GIS&RS]
      - SIE (multi-scale mutual-information spatial info explained) [Song 2026, ISPRS]

    Pass `precomputed` (built via `precompute_spatial_context`) to avoid recomputing
    spatial weights, strata, and y-side baselines across models on the same dataset.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_pred = np.nan_to_num(y_pred, nan=float(np.mean(y_true)))
    resid = y_true - y_pred

    ctx = precomputed if precomputed is not None else precompute_spatial_context(y_true, coords)

    # 1. Moran's I
    mi_y = ctx["morans_i_y"]
    mi_e = compute_morans_i(resid, ctx["W_moran"])
    g_a = (mi_y - mi_e) / mi_y if abs(mi_y) > 1e-6 else 0.0

    # 2. GeoDetector q & DSI (Liu et al. 2026 IJGIS)
    q_y = ctx["q_y"]
    q_e = compute_geodetector_q(resid, ctx["strata"])
    g_h = (q_y - q_e) / q_y if q_y > 1e-6 else 0.0

    ga_c = float(np.clip(g_a, 0.0, 1.0))
    gh_c = float(np.clip(g_h, 0.0, 1.0))
    dsi_h_min = min(ga_c, gh_c)
    dsi_h_prob = max(ga_c, gh_c)
    dsi_h_max = 1.0 - (1.0 - ga_c) * (1.0 - gh_c)

    # 3. DG (Degree of Geocomplexity; Liu et al. 2026 GIS&RS)
    # Note: raw P_i reflects local spatial dissimilarity/complexity;
    # for large N (>15000), compute on deterministic spatial subsample of 10000 for speed.
    sub_idx = ctx["dg_sub_idx"]
    p_y_sub = ctx["dg_p_y"]
    p_e_sub = compute_local_geocomplexity(resid[sub_idx], ctx["W_dg_sub"])
    # Shift to positive scale using shared baseline range for stable ratio or compute mean attenuation
    # Following Eq. 3 of Liu et al. (2026) using unnormalized raw geocomplexity magnitudes:
    # Since positively autocorrelated fields have negative P_i (larger |P_i| = stronger local structure)
    # while spatially random residuals have P_i -> 0, attenuation of local spatial pattern is
    # measured via (|P_0| - |P_r|) / |P_0| aggregated safely, and also raw ratio on shifted field.
    abs_p0 = np.abs(p_y_sub)
    abs_pr = np.abs(p_e_sub)
    mean_abs_p0 = float(np.mean(abs_p0))
    mean_abs_pr = float(np.mean(abs_pr))
    dg_global = (mean_abs_p0 - mean_abs_pr) / mean_abs_p0 if mean_abs_p0 > 1e-8 else 0.0
    # Pointwise median DG on points with non-trivial baseline complexity
    valid_mask = abs_p0 > np.percentile(abs_p0, 20)
    dg_pointwise_med = float(np.median((abs_p0[valid_mask] - abs_pr[valid_mask]) / abs_p0[valid_mask])) if np.any(valid_mask) else 0.0

    # 4. SIE (Song 2026 ISPRS)
    sie_res = compute_multiscale_sie(y_true, resid, coords)

    return {
        "morans_i_y": float(mi_y),
        "morans_i_resid": float(mi_e),
        "dsi_ga": float(g_a),
        "dsi_gh": float(g_h),
        "dsi_h_min": float(dsi_h_min),
        "dsi_h_prob": float(dsi_h_prob),
        "dsi_h_max": float(dsi_h_max),
        "dg_score": float(dg_global),
        "dg_median": float(dg_pointwise_med),
        "sie": float(sie_res["sie"]),
    }


def precompute_spatial_context(y_true: np.ndarray, coords: np.ndarray, random_state: int = 42) -> dict:
    """Precompute dataset-level spatial weights, strata, and target baselines once per dataset."""
    y_true = np.asarray(y_true, dtype=np.float64)
    coords = np.asarray(coords, dtype=np.float64)
    n = len(y_true)

    k_moran = min(8, max(2, n - 1))
    W_moran = _build_knn_weights(coords, k=k_moran, row_standardize=True)
    morans_i_y = compute_morans_i(y_true, W_moran)

    # Spatial strata for GeoDetector q
    n_strata = int(np.clip(n // 30, 4, 12))
    c_std = np.where(coords.std(axis=0) < 1e-12, 1.0, coords.std(axis=0))
    km = KMeans(n_clusters=n_strata, n_init=5, random_state=random_state)
    strata = km.fit_predict((coords - coords.mean(axis=0)) / c_std)
    q_y = compute_geodetector_q(y_true, strata)

    # Cap DG context at 10,000 samples on large datasets
    if n > 10000:
        rng = np.random.default_rng(random_state)
        sub_idx = np.sort(rng.choice(n, size=10000, replace=False))
    else:
        sub_idx = np.arange(n)
    k_dg = min(18, max(5, len(sub_idx) // 10))
    W_dg_sub = _build_knn_weights(coords[sub_idx], k=k_dg, row_standardize=False)
    dg_p_y = compute_local_geocomplexity(y_true[sub_idx], W_dg_sub)

    return {
        "W_moran": W_moran,
        "morans_i_y": morans_i_y,
        "strata": strata,
        "q_y": q_y,
        "dg_sub_idx": sub_idx,
        "W_dg_sub": W_dg_sub,
        "dg_p_y": dg_p_y,
    }
