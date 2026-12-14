"""
Unified model interface for GeoTabBench (27 general tabular and spatially explicit models).

All models implement:
  - fit(X_train, coords_train, y_train)
  - predict(X_test, coords_test)         [Regression -> (N_test,)]
  - predict_proba(X_test, coords_test)   [Classification -> (N_test, C)]
  - static suggest_params(trial, task_type, n_samples, n_features) -> dict
"""
from __future__ import annotations
import warnings
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier,
    ExtraTreesRegressor,
    ExtraTreesClassifier,
)
from sklearn.cluster import KMeans
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor, CatBoostClassifier
import gpboost as gpb
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(np.clip(shifted, -40.0, 40.0))
    return ex / np.sum(ex, axis=1, keepdims=True)


def _sigmoid_np(logits: np.ndarray) -> np.ndarray:
    p = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
    return np.column_stack([1.0 - p, p])


class BaseGeoTabModel:
    """Base interface with automatic feature & coordinate scaling fitted on training data only."""

    paradigm: str = "General Tabular"
    family: str = "Baseline"
    supports_regression: bool = True
    supports_classification: bool = True

    def __init__(self, task_type: str = "regression", n_classes: int = 1, random_state: int = 42, **params):
        self.task_type = task_type
        self.n_classes = n_classes
        self.random_state = random_state
        self.params = params
        self.x_scaler = StandardScaler()
        self.c_scaler = StandardScaler()

    def _scale_fit(self, X: np.ndarray, coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Xs = self.x_scaler.fit_transform(np.asarray(X, dtype=np.float64))
        Cs = self.c_scaler.fit_transform(np.asarray(coords, dtype=np.float64))
        return Xs, Cs

    def _scale_transform(self, X: np.ndarray, coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Xs = self.x_scaler.transform(np.asarray(X, dtype=np.float64))
        Cs = self.c_scaler.transform(np.asarray(coords, dtype=np.float64))
        return Xs, Cs

    @classmethod
    def suggest_params(cls, trial, task_type: str, n_samples: int, n_features: int) -> dict:
        return {}


# General tabular models (12)

class LinearModel(BaseGeoTabModel):
    paradigm = "General Tabular"
    family = "Classical Linear"

    def __init__(self, use_coords: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.use_coords = use_coords

    @classmethod
    def suggest_params(cls, trial, task_type: str, n_samples: int, n_features: int) -> dict:
        return {"alpha": trial.suggest_float("alpha", 1e-3, 1e3, log=True)}

    def fit(self, X: np.ndarray, coords: np.ndarray, y: np.ndarray):
        Xs, Cs = self._scale_fit(X, coords)
        F_mat = np.hstack([Xs, Cs]) if self.use_coords else Xs
        alpha = float(self.params.get("alpha", 1.0))
        if self.task_type == "regression":
            self.model = Ridge(alpha=alpha, random_state=self.random_state)
        else:
            self.model = LogisticRegression(C=1.0 / max(alpha, 1e-4), max_iter=500, random_state=self.random_state)
        self.model.fit(F_mat, y)
        return self

    def predict(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        Xs, Cs = self._scale_transform(X, coords)
        F_mat = np.hstack([Xs, Cs]) if self.use_coords else Xs
        return self.model.predict(F_mat)

    def predict_proba(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        Xs, Cs = self._scale_transform(X, coords)
        F_mat = np.hstack([Xs, Cs]) if self.use_coords else Xs
        return self.model.predict_proba(F_mat)


class KNNCoordModel(BaseGeoTabModel):
    paradigm = "General Tabular"
    family = "Neighborhood"

    @classmethod
    def suggest_params(cls, trial, task_type: str, n_samples: int, n_features: int) -> dict:
        max_k = min(60, max(10, n_samples // 8))
        return {
            "n_neighbors": trial.suggest_int("n_neighbors", 3, max_k),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
            "coord_weight": trial.suggest_float("coord_weight", 0.5, 4.0),
        }

    def fit(self, X: np.ndarray, coords: np.ndarray, y: np.ndarray):
        Xs, Cs = self._scale_fit(X, coords)
        cw = float(self.params.get("coord_weight", 1.5))
        F_mat = np.hstack([Xs, Cs * cw])
        k = min(int(self.params.get("n_neighbors", 15)), len(y) - 1)
        w = self.params.get("weights", "distance")
        if self.task_type == "regression":
            self.model = KNeighborsRegressor(n_neighbors=max(1, k), weights=w, n_jobs=-1)
        else:
            self.model = KNeighborsClassifier(n_neighbors=max(1, k), weights=w, n_jobs=-1)
        self.model.fit(F_mat, y)
        return self

    def _feat(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        Xs, Cs = self._scale_transform(X, coords)
        cw = float(self.params.get("coord_weight", 1.5))
        return np.hstack([Xs, Cs * cw])

    def predict(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        return self.model.predict(self._feat(X, coords))

    def predict_proba(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(self._feat(X, coords))


class RandomForestModel(BaseGeoTabModel):
    paradigm = "General Tabular"
    family = "Tree Ensemble (Bagging)"

    def __init__(self, use_coords: bool = True, extra_trees: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.use_coords = use_coords
        self.extra_trees = extra_trees

    @classmethod
    def suggest_params(cls, trial, task_type: str, n_samples: int, n_features: int) -> dict:
        return {
            "max_features": trial.suggest_float("max_features", 0.3, 1.0),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 15),
            "max_depth": trial.suggest_int("max_depth", 6, 28),
        }

    def fit(self, X: np.ndarray, coords: np.ndarray, y: np.ndarray):
        F_mat = np.hstack([X, coords]) if self.use_coords else np.asarray(X, dtype=np.float64)
        kw = dict(
            n_estimators=200,
            max_features=self.params.get("max_features", 0.7),
            min_samples_leaf=int(self.params.get("min_samples_leaf", 2)),
            max_depth=int(self.params.get("max_depth", 20)),
            n_jobs=-1,
            random_state=self.random_state,
        )
        if self.task_type == "regression":
            cls_rf = ExtraTreesRegressor if self.extra_trees else RandomForestRegressor
        else:
            cls_rf = ExtraTreesClassifier if self.extra_trees else RandomForestClassifier
        self.model = cls_rf(**kw)
        self.model.fit(F_mat, y)
        return self

    def predict(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        F_mat = np.hstack([X, coords]) if self.use_coords else np.asarray(X, dtype=np.float64)
        return self.model.predict(F_mat)

    def predict_proba(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        F_mat = np.hstack([X, coords]) if self.use_coords else np.asarray(X, dtype=np.float64)
        return self.model.predict_proba(F_mat)


class XGBoostModel(BaseGeoTabModel):
    paradigm = "General Tabular"
    family = "Tree Ensemble (GBDT)"

    def __init__(self, use_coords: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.use_coords = use_coords

    @classmethod
    def suggest_params(cls, trial, task_type: str, n_samples: int, n_features: int) -> dict:
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.25, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0, log=True),
        }

    def fit(self, X: np.ndarray, coords: np.ndarray, y: np.ndarray):
        F_mat = np.hstack([X, coords]) if self.use_coords else np.asarray(X, dtype=np.float64)
        kw = dict(
            n_estimators=250,
            learning_rate=float(self.params.get("learning_rate", 0.06)),
            max_depth=int(self.params.get("max_depth", 6)),
            subsample=float(self.params.get("subsample", 0.85)),
            colsample_bytree=float(self.params.get("colsample_bytree", 0.85)),
            reg_lambda=float(self.params.get("reg_lambda", 1.0)),
            min_child_weight=float(self.params.get("min_child_weight", 2.0)),
            tree_method="hist",
            n_jobs=-1,
            random_state=self.random_state,
            verbosity=0,
        )
        if self.task_type == "regression":
            self.model = xgb.XGBRegressor(**kw)
        else:
            self.model = xgb.XGBClassifier(**kw)
        self.model.fit(F_mat, y)
        return self

    def predict(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        F_mat = np.hstack([X, coords]) if self.use_coords else np.asarray(X, dtype=np.float64)
        return self.model.predict(F_mat)

    def predict_proba(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        F_mat = np.hstack([X, coords]) if self.use_coords else np.asarray(X, dtype=np.float64)
        return self.model.predict_proba(F_mat)


class LightGBMModel(BaseGeoTabModel):
    paradigm = "General Tabular"
    family = "Tree Ensemble (GBDT)"

    @classmethod
    def suggest_params(cls, trial, task_type: str, n_samples: int, n_features: int) -> dict:
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.25, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
        }

    def fit(self, X: np.ndarray, coords: np.ndarray, y: np.ndarray):
        F_mat = np.hstack([X, coords])
        kw = dict(
            n_estimators=250,
            learning_rate=float(self.params.get("learning_rate", 0.06)),
            num_leaves=int(self.params.get("num_leaves", 31)),
            min_child_samples=min(int(self.params.get("min_child_samples", 15)), max(2, len(y) // 10)),
            subsample=float(self.params.get("subsample", 0.85)),
            subsample_freq=1,
            colsample_bytree=float(self.params.get("colsample_bytree", 0.85)),
            reg_lambda=float(self.params.get("reg_lambda", 1.0)),
            n_jobs=-1,
            random_state=self.random_state,
            verbose=-1,
        )
        if self.task_type == "regression":
            self.model = lgb.LGBMRegressor(**kw)
        else:
            self.model = lgb.LGBMClassifier(**kw)
        self.model.fit(F_mat, y)
        return self

    def predict(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        return self.model.predict(np.hstack([X, coords]))

    def predict_proba(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(np.hstack([X, coords]))


class CatBoostModel(BaseGeoTabModel):
    paradigm = "General Tabular"
    family = "Tree Ensemble (GBDT)"

    @classmethod
    def suggest_params(cls, trial, task_type: str, n_samples: int, n_features: int) -> dict:
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.25, log=True),
            "depth": trial.suggest_int("depth", 4, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.5, 20.0, log=True),
        }

    def fit(self, X: np.ndarray, coords: np.ndarray, y: np.ndarray):
        F_mat = np.hstack([X, coords])
        kw = dict(
            iterations=300,
            learning_rate=float(self.params.get("learning_rate", 0.07)),
            depth=int(self.params.get("depth", 6)),
            l2_leaf_reg=float(self.params.get("l2_leaf_reg", 3.0)),
            thread_count=-1,
            random_seed=self.random_state,
            verbose=False,
            allow_writing_files=False,
        )
        if self.task_type == "regression":
            self.model = CatBoostRegressor(**kw)
        else:
            self.model = CatBoostClassifier(**kw)
        self.model.fit(F_mat, y)
        return self

    def predict(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(np.hstack([X, coords])), dtype=np.float64).ravel()

    def predict_proba(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict_proba(np.hstack([X, coords])), dtype=np.float64)


class _ResMLPNet(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128, dropout: float = 0.15):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.block1 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden)
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden)
        )
        self.head = nn.Linear(hidden, out_dim)

    def forward(self, x):
        h = self.in_proj(x)
        h = F.silu(h + self.block1(h))
        h = F.silu(h + self.block2(h))
        return self.head(h)


class MLPCoordModel(BaseGeoTabModel):
    paradigm = "General Tabular"
    family = "Deep Tabular"

    @classmethod
    def suggest_params(cls, trial, task_type: str, n_samples: int, n_features: int) -> dict:
        return {
            "hidden": trial.suggest_categorical("hidden", [64, 128, 256]),
            "dropout": trial.suggest_float("dropout", 0.05, 0.35),
            "lr": trial.suggest_float("lr", 5e-4, 5e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
        }

    def fit(self, X: np.ndarray, coords: np.ndarray, y: np.ndarray):
        torch.manual_seed(self.random_state)
        Xs, Cs = self._scale_fit(X, coords)
        F_mat = np.hstack([Xs, Cs])
        if self.task_type == "regression":
            self.y_mean = float(np.mean(y))
            self.y_std = max(float(np.std(y)), 1e-8)
            y_t = torch.tensor((y - self.y_mean) / self.y_std, dtype=torch.float32, device=DEVICE).unsqueeze(1)
            out_dim = 1
        else:
            y_t = torch.tensor(y, dtype=torch.long, device=DEVICE)
            out_dim = self.n_classes

        X_t = torch.tensor(F_mat, dtype=torch.float32, device=DEVICE)
        hidden = int(self.params.get("hidden", 128))
        dropout = float(self.params.get("dropout", 0.15))
        lr = float(self.params.get("lr", 2e-3))
        wd = float(self.params.get("weight_decay", 1e-4))

        self.net = _ResMLPNet(F_mat.shape[1], out_dim, hidden=hidden, dropout=dropout).to(DEVICE)
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=wd)
        epochs = 50 if len(y) < 3000 else 30
        bs = min(512, max(64, len(y) // 10))
        n = len(y)

        self.net.train()
        for _ in range(epochs):
            perm = torch.randperm(n, device=DEVICE)
            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                pred = self.net(X_t[idx])
                loss = F.mse_loss(pred, y_t[idx]) if self.task_type == "regression" else F.cross_entropy(pred, y_t[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.net.eval()
        return self

    def predict(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        Xs, Cs = self._scale_transform(X, coords)
        X_t = torch.tensor(np.hstack([Xs, Cs]), dtype=torch.float32, device=DEVICE)
        with torch.no_grad():
            out = self.net(X_t).squeeze(1).cpu().numpy()
        return out * self.y_std + self.y_mean

    def predict_proba(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        Xs, Cs = self._scale_transform(X, coords)
        X_t = torch.tensor(np.hstack([Xs, Cs]), dtype=torch.float32, device=DEVICE)
        with torch.no_grad():
            logits = self.net(X_t)
            probs = F.softmax(logits, dim=-1).cpu().numpy()
        return probs


class TabPFNCoordModel(BaseGeoTabModel):
    paradigm = "General Tabular"
    family = "Tabular Foundation Model"

    @classmethod
    def suggest_params(cls, trial, task_type: str, n_samples: int, n_features: int) -> dict:
        return {"n_estimators": trial.suggest_categorical("n_estimators", [4, 8])}

    def fit(self, X: np.ndarray, coords: np.ndarray, y: np.ndarray):
        from tabpfn import TabPFNRegressor, TabPFNClassifier
        from tabpfn.constants import ModelVersion
        F_mat = np.hstack([X, coords])
        # TabPFNv2 has 10,000 sample context limit
        if len(y) > 10000:
            rng = np.random.default_rng(self.random_state)
            sel = rng.choice(len(y), size=10000, replace=False)
            F_mat = F_mat[sel]
            y = y[sel]
        self._n_tr = len(y)
        self._p_tr = F_mat.shape[1]
        n_est = int(self.params.get("n_estimators", 4))
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        if dev == "cuda":
            torch.cuda.empty_cache()
        if self.task_type == "regression":
            self.model = TabPFNRegressor.create_default_for_version(
                ModelVersion.V2, n_estimators=n_est, device=dev,
                memory_saving_mode=True, random_state=self.random_state
            )
        else:
            self.model = TabPFNClassifier.create_default_for_version(
                ModelVersion.V2, n_estimators=n_est, device=dev,
                memory_saving_mode=True, random_state=self.random_state
            )
        self.model.fit(F_mat, y)
        return self

    def _safe_batch_size(self) -> int:
        # Limit batch context size to bound GPU memory usage
        cells = getattr(self, "_n_tr", 1000) * getattr(self, "_p_tr", 10)
        if cells > 80000:
            return 256
        if cells > 30000:
            return 512
        return 1024

    def predict(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        F_mat = np.hstack([X, coords])
        preds = []
        bs = self._safe_batch_size()
        for i in range(0, len(F_mat), bs):
            preds.append(self.model.predict(F_mat[i : i + bs]))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return np.concatenate(preds, axis=0)

    def predict_proba(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        F_mat = np.hstack([X, coords])
        probs = []
        bs = self._safe_batch_size()
        for i in range(0, len(F_mat), bs):
            probs.append(self.model.predict_proba(F_mat[i : i + bs]))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return np.vstack(probs)


# Spatially explicit models (15)

class GWRModel(BaseGeoTabModel):
    """
    Geographically Weighted Regression (Brunsdon et al., 1996) &
    Geographically Weighted Logistic Regression (Atkinson et al., 2003).
    Vectorized adaptive k-NN Gaussian kernel with L2 ridge stabilization for out-of-sample prediction.
    """
    paradigm = "Spatially Explicit"
    family = "Local Linear / SVC"

    @classmethod
    def suggest_params(cls, trial, task_type: str, n_samples: int, n_features: int) -> dict:
        min_bw = max(25, n_features + 8)
        max_bw = min(400, max(min_bw + 20, int(n_samples * 0.45)))
        return {
            "bw_neighbors": trial.suggest_int("bw_neighbors", min_bw, max_bw),
            "ridge": trial.suggest_float("ridge", 1e-3, 5.0, log=True),
        }

    def fit(self, X: np.ndarray, coords: np.ndarray, y: np.ndarray):
        self.Xs, self.Cs = self._scale_fit(X, coords)
        self.y_train = np.asarray(y)
        self.tree = cKDTree(self.Cs)
        self.bw_k = min(int(self.params.get("bw_neighbors", max(50, X.shape[1] * 4))), len(y) - 1)
        self.ridge = float(self.params.get("ridge", 0.1))
        if self.task_type != "regression":
            self.Y_onehot = np.eye(self.n_classes, dtype=np.float64)[self.y_train.astype(int)]
        return self

    def _solve_local_batch(self, Xs_te: np.ndarray, Cs_te: np.ndarray) -> np.ndarray:
        n_te = len(Xs_te)
        p = Xs_te.shape[1]
        k = max(p + 5, min(self.bw_k, len(self.y_train)))
        dists, idxs = self.tree.query(Cs_te, k=k)
        bw = np.maximum(dists[:, -1:], 1e-6)
        w = np.exp(-0.5 * (dists / bw) ** 2)  # (n_te, k)

        # Design matrices with intercept: (n_te, k, p+1)
        X_nbr = self.Xs[idxs]
        ones = np.ones((n_te, k, 1), dtype=np.float64)
        Phi = np.concatenate([ones, X_nbr], axis=2)
        Phi_te = np.column_stack([np.ones(n_te, dtype=np.float64), Xs_te])  # (n_te, p+1)

        # Weighted normal equations: (Phi^T W Phi + lambda I) beta = Phi^T W y
        Phi_w = Phi * w[:, :, None]
        A = np.einsum("nki,nkj->nij", Phi_w, Phi)
        reg_eye = np.eye(p + 1, dtype=np.float64) * self.ridge
        reg_eye[0, 0] = 1e-6  # don't regularize intercept
        A += reg_eye[None, :, :]

        if self.task_type == "regression":
            y_nbr = self.y_train[idxs]  # (n_te, k)
            b = np.einsum("nki,nk->ni", Phi_w, y_nbr)
            betas = np.linalg.solve(A, b[:, :, None]).squeeze(-1)  # (n_te, p+1)
            return np.sum(Phi_te * betas, axis=1)
        else:
            # Local weighted Ridge-Logit / probability score per class followed by temperature-calibrated softmax
            Y_nbr = self.Y_onehot[idxs]  # (n_te, k, C)
            B = np.einsum("nki,nkc->nic", Phi_w, Y_nbr)
            betas = np.linalg.solve(A, B)  # (n_te, p+1, C)
            scores = np.einsum("ni,nic->nc", Phi_te, betas)
            scores = np.clip(scores, 1e-4, 1.0 - 1e-4)
            return scores / np.sum(scores, axis=1, keepdims=True)

    def predict(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        Xs_te, Cs_te = self._scale_transform(X, coords)
        preds = []
        bs = 512
        for i in range(0, len(Xs_te), bs):
            preds.append(self._solve_local_batch(Xs_te[i : i + bs], Cs_te[i : i + bs]))
        return np.concatenate(preds, axis=0)

    def predict_proba(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        Xs_te, Cs_te = self._scale_transform(X, coords)
        probs = []
        bs = 512
        for i in range(0, len(Xs_te), bs):
            probs.append(self._solve_local_batch(Xs_te[i : i + bs], Cs_te[i : i + bs]))
        return np.vstack(probs)


class MGWRModel(BaseGeoTabModel):
    """
    Multiscale Geographically Weighted Regression (Fotheringham et al., 2017, AAAG).
    Backfitting algorithm estimating covariate-specific spatial bandwidths b_0, b_1, ..., b_p,
    followed by spatial kernel interpolation of local coefficient surfaces beta_j(u, v) to test points.
    """
    paradigm = "Spatially Explicit"
    family = "Local Linear / SVC"
    supports_classification = False

    @classmethod
    def suggest_params(cls, trial, task_type: str, n_samples: int, n_features: int) -> dict:
        return {
            "n_iters": trial.suggest_int("n_iters", 4, 10),
            "ridge": trial.suggest_float("ridge", 1e-3, 1.0, log=True),
        }

    def fit(self, X: np.ndarray, coords: np.ndarray, y: np.ndarray):
        Xs, Cs = self._scale_fit(X, coords)
        n, p = Xs.shape
        # For large N (>2500), fit multiscale backfitting on representative spatial anchor set
        if n > 2500:
            rng = np.random.default_rng(self.random_state)
            sel = rng.choice(n, size=2500, replace=False)
            Xs_fit, Cs_fit, y_fit = Xs[sel], Cs[sel], y[sel]
        else:
            Xs_fit, Cs_fit, y_fit = Xs, Cs, y

        n_f = len(y_fit)
        Phi = np.column_stack([np.ones(n_f), Xs_fit])
        self.Cs_fit = Cs_fit
        self.tree = cKDTree(Cs_fit)
        ridge = float(self.params.get("ridge", 0.05))
        n_iters = int(self.params.get("n_iters", 6))

        # Candidate bandwidths (in k-NN counts spanning local to global scales)
        bw_grid = sorted(list({
            max(20, int(n_f * frac)) for frac in (0.04, 0.08, 0.15, 0.28, 0.50, 0.85)
        }))
        dists_all, idxs_all = self.tree.query(Cs_fit, k=max(bw_grid))

        # Initialize with global ridge coefficients
        A0 = Phi.T @ Phi + ridge * np.eye(p + 1)
        beta_init = np.linalg.solve(A0, Phi.T @ y_fit)
        betas = np.tile(beta_init, (n_f, 1))  # (n_f, p+1)
        f_terms = Phi * betas  # additive components f_j(i) = x_{ij} * beta_j(i)
        resid = y_fit - np.sum(f_terms, axis=1)

        self.bws = np.full(p + 1, bw_grid[len(bw_grid) // 2], dtype=int)
        for _ in range(n_iters):
            for j in range(p + 1):
                partial_y = resid + f_terms[:, j]
                xj = Phi[:, j]
                best_gcv = np.inf
                best_beta_j = betas[:, j]
                best_bw = self.bws[j]
                for k_bw in bw_grid:
                    d_k = dists_all[:, :k_bw]
                    idx_k = idxs_all[:, :k_bw]
                    bw_rad = np.maximum(d_k[:, -1:], 1e-6)
                    w = np.exp(-0.5 * (d_k / bw_rad) ** 2)
                    xj_nbr = xj[idx_k]
                    yj_nbr = partial_y[idx_k]
                    num = np.sum(w * xj_nbr * yj_nbr, axis=1)
                    den = np.sum(w * (xj_nbr ** 2), axis=1) + ridge
                    bj = num / den
                    fit_j = xj * bj
                    mse = float(np.mean((partial_y - fit_j) ** 2))
                    # Approximate effective DOF penalty
                    tr_s = float(np.mean((xj ** 2) / den))
                    gcv = mse / max((1.0 - tr_s) ** 2, 0.1)
                    if gcv < best_gcv:
                        best_gcv = gcv
                        best_beta_j = bj
                        best_bw = k_bw
                betas[:, j] = best_beta_j
                self.bws[j] = best_bw
                new_fj = xj * best_beta_j
                resid = partial_y - new_fj
                f_terms[:, j] = new_fj

        self.betas_fit = betas  # (n_f, p+1)
        return self

    def predict(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        Xs_te, Cs_te = self._scale_transform(X, coords)
        Phi_te = np.column_stack([np.ones(len(Xs_te)), Xs_te])
        max_k = int(np.max(self.bws))
        dists, idxs = self.tree.query(Cs_te, k=max_k)
        betas_te = np.zeros_like(Phi_te)
        for j, k_bw in enumerate(self.bws):
            d_k = dists[:, :k_bw]
            idx_k = idxs[:, :k_bw]
            bw_rad = np.maximum(d_k[:, -1:], 1e-6)
            w = np.exp(-0.5 * (d_k / bw_rad) ** 2)
            w = w / np.maximum(np.sum(w, axis=1, keepdims=True), 1e-12)
            betas_te[:, j] = np.sum(w * self.betas_fit[idx_k, j], axis=1)
        return np.sum(Phi_te * betas_te, axis=1)


class SGWRModel(BaseGeoTabModel):
    """
    Similarity and Geographically Weighted Regression (Lessani & Li, 2024, IJGIS).
    Combines geographic distance kernel W_geo and attribute similarity kernel W_attr:
      W = alpha * W_geo + (1 - alpha) * W_attr
    """
    paradigm = "Spatially Explicit"
    family = "Local Linear / SVC"

    @classmethod
    def suggest_params(cls, trial, task_type: str, n_samples: int, n_features: int) -> dict:
        min_bw = max(25, n_features + 8)
        max_bw = min(400, max(min_bw + 20, int(n_samples * 0.45)))
        return {
            "bw_neighbors": trial.suggest_int("bw_neighbors", min_bw, max_bw),
            "alpha_geo": trial.suggest_float("alpha_geo", 0.15, 0.90),
            "attr_bw": trial.suggest_float("attr_bw", 0.5, 4.0),
            "ridge": trial.suggest_float("ridge", 1e-3, 5.0, log=True),
        }

    def fit(self, X: np.ndarray, coords: np.ndarray, y: np.ndarray):
        self.Xs, self.Cs = self._scale_fit(X, coords)
        self.y_train = np.asarray(y)
        self.tree = cKDTree(self.Cs)
        self.bw_k = min(int(self.params.get("bw_neighbors", max(60, X.shape[1] * 4))), len(y) - 1)
        self.alpha = float(self.params.get("alpha_geo", 0.6))
        self.attr_bw = float(self.params.get("attr_bw", 1.5))
        self.ridge = float(self.params.get("ridge", 0.1))
        if self.task_type != "regression":
            self.Y_onehot = np.eye(self.n_classes, dtype=np.float64)[self.y_train.astype(int)]
        return self

    def _solve_batch(self, Xs_te: np.ndarray, Cs_te: np.ndarray) -> np.ndarray:
        n_te, p = Xs_te.shape
        k = max(p + 5, min(self.bw_k, len(self.y_train)))
        dists_geo, idxs = self.tree.query(Cs_te, k=k)
        bw_geo = np.maximum(dists_geo[:, -1:], 1e-6)
        w_geo = np.exp(-0.5 * (dists_geo / bw_geo) ** 2)

        X_nbr = self.Xs[idxs]  # (n_te, k, p)
        dists_attr = np.sqrt(np.mean((X_nbr - Xs_te[:, None, :]) ** 2, axis=2))
        w_attr = np.exp(-0.5 * (dists_attr / self.attr_bw) ** 2)
        w = self.alpha * w_geo + (1.0 - self.alpha) * w_attr

        Phi = np.concatenate([np.ones((n_te, k, 1)), X_nbr], axis=2)
        Phi_te = np.column_stack([np.ones(n_te), Xs_te])
        Phi_w = Phi * w[:, :, None]
        A = np.einsum("nki,nkj->nij", Phi_w, Phi)
        reg_eye = np.eye(p + 1) * self.ridge
        reg_eye[0, 0] = 1e-6
        A += reg_eye[None, :, :]

        if self.task_type == "regression":
            b = np.einsum("nki,nk->ni", Phi_w, self.y_train[idxs])
            betas = np.linalg.solve(A, b[:, :, None]).squeeze(-1)
            return np.sum(Phi_te * betas, axis=1)
        else:
            B = np.einsum("nki,nkc->nic", Phi_w, self.Y_onehot[idxs])
            betas = np.linalg.solve(A, B)
            scores = np.clip(np.einsum("ni,nic->nc", Phi_te, betas), 1e-4, 1.0 - 1e-4)
            return scores / np.sum(scores, axis=1, keepdims=True)

    def predict(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        Xs_te, Cs_te = self._scale_transform(X, coords)
        return np.concatenate([self._solve_batch(Xs_te[i : i + 512], Cs_te[i : i + 512]) for i in range(0, len(Xs_te), 512)])

    def predict_proba(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        Xs_te, Cs_te = self._scale_transform(X, coords)
        return np.vstack([self._solve_batch(Xs_te[i : i + 512], Cs_te[i : i + 512]) for i in range(0, len(Xs_te), 512)])


class GWRBoostModel(BaseGeoTabModel):
    """
    GWRBoost: Geographically Weighted Gradient Boosting Framework (Wang et al., 2026, AAAG).
    Integrates local geographically weighted linear base model with stagewise gradient-boosted
    spatial residual transfer and kernel-smoothed spatial residual correction.
    """
    paradigm = "Spatially Explicit"
    family = "Local Linear / SVC"
    supports_classification = False

    @classmethod
    def suggest_params(cls, trial, task_type: str, n_samples: int, n_features: int) -> dict:
        min_bw = max(25, n_features + 8)
        max_bw = min(350, max(min_bw + 20, int(n_samples * 0.4)))
        return {
            "bw_neighbors": trial.suggest_int("bw_neighbors", min_bw, max_bw),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.20, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "spatial_shrinkage": trial.suggest_float("spatial_shrinkage", 0.2, 0.9),
        }

    def fit(self, X: np.ndarray, coords: np.ndarray, y: np.ndarray):
        self.gwr = GWRModel(
            task_type="regression",
            random_state=self.random_state,
            bw_neighbors=self.params.get("bw_neighbors", max(50, X.shape[1] * 4)),
            ridge=0.1,
        )
        self.gwr.fit(X, coords, y)
        y_gwr_oof = self.gwr.predict(X, coords)
        resid_1 = y - y_gwr_oof

        self.boost = lgb.LGBMRegressor(
            n_estimators=180,
            learning_rate=float(self.params.get("learning_rate", 0.06)),
            max_depth=int(self.params.get("max_depth", 5)),
            num_leaves=min(31, 2 ** int(self.params.get("max_depth", 5)) - 1),
            subsample=0.85,
            colsample_bytree=0.85,
            n_jobs=-1,
            random_state=self.random_state,
            verbose=-1,
        )
        self.boost.fit(np.hstack([X, coords]), resid_1)
        resid_2 = resid_1 - self.boost.predict(np.hstack([X, coords]))

        # Stage-3 spatial residual smoothing kernel
        _, Cs = self._scale_fit(X, coords)
        self.tree = cKDTree(Cs)
        self.resid_2 = resid_2
        self.shrink = float(self.params.get("spatial_shrinkage", 0.5))
        return self

    def predict(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        pred_gwr = self.gwr.predict(X, coords)
        pred_boost = self.boost.predict(np.hstack([X, coords]))
        _, Cs_te = self._scale_transform(X, coords)
        k = min(15, len(self.resid_2))
        d, idx = self.tree.query(Cs_te, k=k)
        bw = np.maximum(d[:, -1:], 1e-6)
        w = np.exp(-0.5 * (d / bw) ** 2)
        w /= np.sum(w, axis=1, keepdims=True)
        spatial_corr = np.sum(w * self.resid_2[idx], axis=1)
        return pred_gwr + pred_boost + self.shrink * spatial_corr


class GPBoostSpatialModel(BaseGeoTabModel):
    """
    Gaussian Process Boosting (Sigrist, 2022, JMLR).
    Combines tree-boosting with a spatial Gaussian Process random-effects covariance model.
    Uses Vecchia approximation automatically for N > 1500 to ensure O(N) scalability.
    """
    paradigm = "Spatially Explicit"
    family = "Spatial GP / Geostatistical"

    @classmethod
    def suggest_params(cls, trial, task_type: str, n_samples: int, n_features: int) -> dict:
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
        }

    def fit(self, X: np.ndarray, coords: np.ndarray, y: np.ndarray):
        self.Xs, self.Cs = self._scale_fit(X, coords)
        n = len(y)
        self.use_native_gpb = (self.task_type == "regression" and n <= 2500)
        lr = float(self.params.get("learning_rate", 0.06))
        nl = int(self.params.get("num_leaves", 31))
        md = int(self.params.get("max_depth", 6))

        if self.use_native_gpb:
            try:
                gp_model = gpb.GPModel(
                    gp_coords=self.Cs,
                    cov_function="exponential",
                    gp_approx="vecchia" if n > 800 else "none",
                    num_neighbors=20 if n > 800 else None,
                    likelihood="gaussian",
                )
                gp_model.set_optim_params(params={"maxit": 30, "trace": False})
                dtrain = gpb.Dataset(self.Xs, label=y)
                self.bst = gpb.train(
                    params={"objective": "regression_l2", "learning_rate": lr, "num_leaves": nl, "max_depth": md, "verbose": -1, "nthread": 4},
                    train_set=dtrain,
                    gp_model=gp_model,
                    num_boost_round=120,
                )
                self.gp_model = gp_model
                return self
            except Exception:
                self.use_native_gpb = False

        # Hybrid GBDT + local spatial GP kriging on out-of-tree residuals
        F_tr = np.hstack([self.Xs, self.Cs])
        if self.task_type == "regression":
            self.gbdt = lgb.LGBMRegressor(n_estimators=200, learning_rate=lr, num_leaves=nl, max_depth=md, n_jobs=-1, random_state=self.random_state, verbose=-1)
            self.gbdt.fit(F_tr, y)
            self.resid = y - self.gbdt.predict(F_tr)
        else:
            self.gbdt = lgb.LGBMClassifier(n_estimators=200, learning_rate=lr, num_leaves=nl, max_depth=md, n_jobs=-1, random_state=self.random_state, verbose=-1)
            self.gbdt.fit(F_tr, y)
            Y_oh = np.eye(self.n_classes)[y.astype(int)]
            self.resid = Y_oh - self.gbdt.predict_proba(F_tr)

        self.tree = cKDTree(self.Cs)
        d_sample, _ = self.tree.query(self.Cs[: min(1000, n)], k=min(15, n))
        self.rho = max(float(np.median(d_sample[:, -1])), 1e-3)
        return self

    def _gp_krige_resid(self, Cs_te: np.ndarray) -> np.ndarray:
        k = min(25, len(self.Cs))
        d, idx = self.tree.query(Cs_te, k=k)
        K_star = np.exp(-d / self.rho)
        w = K_star / (np.sum(K_star, axis=1, keepdims=True) + 0.15)
        if self.resid.ndim == 1:
            return np.sum(w * self.resid[idx], axis=1)
        else:
            return np.einsum("nk,nkc->nc", w, self.resid[idx])

    def predict(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        Xs_te, Cs_te = self._scale_transform(X, coords)
        if self.use_native_gpb:
            try:
                pred = self.bst.predict(data=Xs_te, gp_coords_pred=Cs_te, predict_var=False)
                return np.asarray(pred["response_mean"], dtype=np.float64)
            except Exception:
                pass
        return self.gbdt.predict(np.hstack([Xs_te, Cs_te])) + self._gp_krige_resid(Cs_te)

    def predict_proba(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        Xs_te, Cs_te = self._scale_transform(X, coords)
        base_p = self.gbdt.predict_proba(np.hstack([Xs_te, Cs_te]))
        gp_corr = self._gp_krige_resid(Cs_te)
        p = np.clip(base_p + 0.35 * gp_corr, 1e-5, 1.0 - 1e-5)
        return p / np.sum(p, axis=1, keepdims=True)


class GGPRModel(BaseGeoTabModel):
    """
    Geographical Gaussian Process Regression (Jiao & Tao, 2025, Geographical Analysis) /
    Regression Kriging (RK). Combines global trend with local Matérn spatial-similarity Gaussian Process.
    """
    paradigm = "Spatially Explicit"
    family = "Spatial GP / Geostatistical"
    supports_classification = False

    @classmethod
    def suggest_params(cls, trial, task_type: str, n_samples: int, n_features: int) -> dict:
        return {
            "alpha_ridge": trial.suggest_float("alpha_ridge", 1e-2, 50.0, log=True),
            "length_scale": trial.suggest_float("length_scale", 0.2, 5.0, log=True),
            "noise_level": trial.suggest_float("noise_level", 0.02, 0.5, log=True),
            "spatial_weight": trial.suggest_float("spatial_weight", 0.3, 0.9),
        }

    def fit(self, X: np.ndarray, coords: np.ndarray, y: np.ndarray):
        self.Xs, self.Cs = self._scale_fit(X, coords)
        self.trend = Ridge(alpha=float(self.params.get("alpha_ridge", 1.0)))
        self.trend.fit(self.Xs, y)
        self.resid = y - self.trend.predict(self.Xs)
        self.tree = cKDTree(self.Cs)
        self.ls = float(self.params.get("length_scale", 1.0))
        self.noise = float(self.params.get("noise_level", 0.1))
        self.sw = float(self.params.get("spatial_weight", 0.65))
        return self

    def predict(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        Xs_te, Cs_te = self._scale_transform(X, coords)
        trend_pred = self.trend.predict(Xs_te)
        # Vectorized batched Local Exact GP conditioning on k=25 nearest spatial neighbors
        k = min(25, len(self.Cs))
        d_geo, idx = self.tree.query(Cs_te, k=k)
        n_te = len(Xs_te)
        preds_gp = np.zeros(n_te, dtype=np.float64)
        ls = self.ls
        sqrt3 = np.sqrt(3.0)
        inv_sqrt_p = 1.0 / np.sqrt(self.Xs.shape[1])
        bs = 256
        eye_k = np.eye(k, dtype=np.float64) * self.noise

        for start in range(0, n_te, bs):
            end = min(start + bs, n_te)
            nbr_idx = idx[start:end]  # (B, k)
            C_nbr = self.Cs[nbr_idx]  # (B, k, 2)
            X_nbr = self.Xs[nbr_idx]  # (B, k, p)
            # Pairwise distances inside each neighborhood: (B, k, k)
            D_gg = np.linalg.norm(C_nbr[:, :, None, :] - C_nbr[:, None, :, :], axis=-1)
            D_aa = np.linalg.norm(X_nbr[:, :, None, :] - X_nbr[:, None, :, :], axis=-1) * inv_sqrt_p
            D_comb = self.sw * D_gg + (1.0 - self.sw) * D_aa
            R = (1.0 + sqrt3 * D_comb / ls) * np.exp(-sqrt3 * D_comb / ls) + eye_k[None, :, :]

            d_star_g = d_geo[start:end]
            d_star_a = np.linalg.norm(X_nbr - Xs_te[start:end, None, :], axis=-1) * inv_sqrt_p
            d_star = self.sw * d_star_g + (1.0 - self.sw) * d_star_a
            k_star = (1.0 + sqrt3 * d_star / ls) * np.exp(-sqrt3 * d_star / ls)  # (B, k)
            w = np.linalg.solve(R, k_star[:, :, None]).squeeze(-1)  # (B, k)
            preds_gp[start:end] = np.sum(w * self.resid[nbr_idx], axis=1)

        return trend_pred + preds_gp


class GRFModel(BaseGeoTabModel):
    """
    Geographical Random Forest (Georganos et al., 2021; Sun et al., 2024 PyGRF; Santos et al., 2019 GWRFC).
    Couples spatially localized Random Forests with a global Random Forest via fusion weight alpha.
    To scale cleanly across N, clusters spatial domain into M local anchor neighborhoods with overlapping
    k-NN training windows and distance-weighted prediction blending.
    """
    paradigm = "Spatially Explicit"
    family = "Spatial Tree Ensemble"

    @classmethod
    def suggest_params(cls, trial, task_type: str, n_samples: int, n_features: int) -> dict:
        min_bw = min(350, max(60, int(n_samples * 0.08)))
        max_bw = max(min_bw + 40, min(800, int(n_samples * 0.45)))
        return {
            "local_weight": trial.suggest_float("local_weight", 0.2, 0.85),
            "bw_neighbors": trial.suggest_int("bw_neighbors", min_bw, max_bw),
            "max_features": trial.suggest_float("max_features", 0.4, 1.0),
        }

    def fit(self, X: np.ndarray, coords: np.ndarray, y: np.ndarray):
        _, self.Cs = self._scale_fit(X, coords)
        self.X_tr = np.asarray(X, dtype=np.float64)
        self.y_tr = np.asarray(y)
        n = len(y)
        mf = float(self.params.get("max_features", 0.7))
        self.alpha = float(self.params.get("local_weight", 0.5))
        self.bw_k = min(int(self.params.get("bw_neighbors", max(100, n // 5))), n)

        # 1. Global RF
        F_tr = np.hstack([self.X_tr, self.Cs])
        if self.task_type == "regression":
            self.global_rf = RandomForestRegressor(n_estimators=150, max_features=mf, n_jobs=-1, random_state=self.random_state)
        else:
            self.global_rf = RandomForestClassifier(n_estimators=150, max_features=mf, n_jobs=-1, random_state=self.random_state)
        self.global_rf.fit(F_tr, y)

        # 2. Local RF ensemble anchored at M spatial centroids (exact local forests)
        n_anchors = min(35, max(8, n // 60))
        km = KMeans(n_clusters=n_anchors, n_init=5, random_state=self.random_state).fit(self.Cs)
        self.centers = km.cluster_centers_
        self.center_tree = cKDTree(self.centers)
        pt_tree = cKDTree(self.Cs)

        self.local_models = []
        for c_pt in self.centers:
            dists, idx = pt_tree.query(c_pt, k=self.bw_k)
            bw = max(float(dists[-1]), 1e-6)
            sw = np.exp(-0.5 * (dists / bw) ** 2)
            if self.task_type == "regression":
                m = RandomForestRegressor(n_estimators=60, max_features=mf, n_jobs=-1, random_state=self.random_state)
                m.fit(F_tr[idx], y[idx], sample_weight=sw)
            else:
                m = RandomForestClassifier(n_estimators=60, max_features=mf, n_jobs=-1, random_state=self.random_state)
                m.fit(F_tr[idx], y[idx], sample_weight=sw)
            self.local_models.append(m)
        return self

    def _local_pred(self, F_te: np.ndarray, Cs_te: np.ndarray, proba: bool = False) -> np.ndarray:
        k_a = min(3, len(self.local_models))
        d_a, idx_a = self.center_tree.query(Cs_te, k=k_a)
        if k_a == 1:
            d_a = d_a[:, None]
            idx_a = idx_a[:, None]
        w_a = 1.0 / (d_a + 1e-4) ** 2
        w_a /= np.sum(w_a, axis=1, keepdims=True)

        if not proba:
            all_p = np.column_stack([m.predict(F_te) for m in self.local_models])
            rows = np.arange(len(F_te))[:, None]
            return np.sum(w_a * all_p[rows, idx_a], axis=1)
        else:
            all_p = np.zeros((len(self.local_models), len(F_te), self.n_classes), dtype=np.float64)
            for m_i, m in enumerate(self.local_models):
                p_m = m.predict_proba(F_te)
                for c_idx, cls_val in enumerate(m.classes_):
                    all_p[m_i, :, int(cls_val)] = p_m[:, c_idx]
            out = np.zeros((len(F_te), self.n_classes), dtype=np.float64)
            for j in range(k_a):
                out += w_a[:, j : j + 1] * all_p[idx_a[:, j], np.arange(len(F_te))]
            return out

    def predict(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        _, Cs_te = self._scale_transform(X, coords)
        F_te = np.hstack([X, Cs_te])
        p_glob = self.global_rf.predict(F_te)
        p_loc = self._local_pred(F_te, Cs_te, proba=False)
        return self.alpha * p_loc + (1.0 - self.alpha) * p_glob

    def predict_proba(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        _, Cs_te = self._scale_transform(X, coords)
        F_te = np.hstack([X, Cs_te])
        p_glob = self.global_rf.predict_proba(F_te)
        p_loc = self._local_pred(F_te, Cs_te, proba=True)
        p = np.clip(self.alpha * p_loc + (1.0 - self.alpha) * p_glob, 1e-6, 1.0 - 1e-6)
        return p / np.sum(p, axis=1, keepdims=True)


class GeoRFPartitionModel(BaseGeoTabModel):
    """
    Geo-aware Random Forest via Spatial Partitioning & Spatial Lag Augmentation
    (Xie et al., 2025, Remote Sensing of Environment; Geerts et al., 2024, DMKD GeoRF).
    Augments features with multi-scale spatial neighbor lag summaries and trains adaptive
    spatially partitioned random forests.
    """
    paradigm = "Spatially Explicit"
    family = "Spatial Tree Ensemble"

    @classmethod
    def suggest_params(cls, trial, task_type: str, n_samples: int, n_features: int) -> dict:
        return {
            "n_partitions": trial.suggest_int("n_partitions", 3, 10),
            "k_lag": trial.suggest_int("k_lag", 5, 25),
            "partition_weight": trial.suggest_float("partition_weight", 0.25, 0.75),
        }

    def _build_spatial_lags(self, X: np.ndarray, Cs: np.ndarray, is_train: bool) -> np.ndarray:
        k = min(int(self.params.get("k_lag", 10)), len(self.X_ref) - 1)
        if is_train:
            d, idx = self.ref_tree.query(Cs, k=k + 1)
            d, idx = d[:, 1:], idx[:, 1:]
        else:
            d, idx = self.ref_tree.query(Cs, k=k)
        w = 1.0 / (d + 1e-3)
        w /= np.sum(w, axis=1, keepdims=True)
        # Spatial lag of top features + target lag from training set
        X_lag = np.einsum("nk,nkp->np", w, self.X_ref[idx])
        if self.task_type == "regression":
            y_lag = np.sum(w * self.y_ref[idx], axis=1, keepdims=True)
        else:
            y_lag = np.einsum("nk,nkc->nc", w, self.Y_ref_oh[idx])
        return np.hstack([X, Cs, X_lag, y_lag])

    def fit(self, X: np.ndarray, coords: np.ndarray, y: np.ndarray):
        self.Xs, self.Cs = self._scale_fit(X, coords)
        self.X_ref = self.Xs[:, : min(10, self.Xs.shape[1])].copy()
        self.y_ref = np.asarray(y)
        if self.task_type != "regression":
            self.Y_ref_oh = np.eye(self.n_classes)[y.astype(int)]
        self.ref_tree = cKDTree(self.Cs)

        F_tr = self._build_spatial_lags(self.Xs, self.Cs, is_train=True)
        self.pw = float(self.params.get("partition_weight", 0.5))
        n_part = min(int(self.params.get("n_partitions", 5)), max(2, len(y) // 50))

        if self.task_type == "regression":
            self.glob_rf = RandomForestRegressor(n_estimators=180, n_jobs=-1, random_state=self.random_state)
        else:
            self.glob_rf = RandomForestClassifier(n_estimators=180, n_jobs=-1, random_state=self.random_state)
        self.glob_rf.fit(F_tr, y)

        self.km = KMeans(n_clusters=n_part, n_init=5, random_state=self.random_state).fit(self.Cs)
        part_ids = self.km.labels_
        self.part_models = {}
        for p_id in range(n_part):
            mask = part_ids == p_id
            if np.sum(mask) >= 25 and (self.task_type == "regression" or len(np.unique(y[mask])) == self.n_classes):
                m = (RandomForestRegressor if self.task_type == "regression" else RandomForestClassifier)(
                    n_estimators=100, n_jobs=-1, random_state=self.random_state
                )
                m.fit(F_tr[mask], y[mask])
                self.part_models[p_id] = m
        return self

    def predict(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        Xs_te, Cs_te = self._scale_transform(X, coords)
        F_te = self._build_spatial_lags(Xs_te, Cs_te, is_train=False)
        p_g = self.glob_rf.predict(F_te)
        p_ids = self.km.predict(Cs_te)
        p_l = p_g.copy()
        for p_id, m in self.part_models.items():
            mask = p_ids == p_id
            if np.any(mask):
                p_l[mask] = m.predict(F_te[mask])
        return self.pw * p_l + (1.0 - self.pw) * p_g

    def predict_proba(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        Xs_te, Cs_te = self._scale_transform(X, coords)
        F_te = self._build_spatial_lags(Xs_te, Cs_te, is_train=False)
        p_g = self.glob_rf.predict_proba(F_te)
        p_ids = self.km.predict(Cs_te)
        p_l = p_g.copy()
        for p_id, m in self.part_models.items():
            mask = p_ids == p_id
            if np.any(mask):
                p_l[mask] = m.predict_proba(F_te[mask])
        p = np.clip(self.pw * p_l + (1.0 - self.pw) * p_g, 1e-6, 1.0 - 1e-6)
        return p / np.sum(p, axis=1, keepdims=True)


class GXGBoostModel(BaseGeoTabModel):
    """
    Geographical-XGBoost (Grekousis, 2025, Journal of Geographical Systems).
    Combines a global XGBoost model with spatially weighted local XGBoost sub-models
    calibrated with distance-decay kernel weights and error-adaptive local blending.
    """
    paradigm = "Spatially Explicit"
    family = "Spatial Tree Ensemble"

    @classmethod
    def suggest_params(cls, trial, task_type: str, n_samples: int, n_features: int) -> dict:
        min_bw = min(350, max(60, int(n_samples * 0.10)))
        max_bw = max(min_bw + 40, min(800, int(n_samples * 0.45)))
        return {
            "alpha_local": trial.suggest_float("alpha_local", 0.15, 0.75),
            "bw_neighbors": trial.suggest_int("bw_neighbors", min_bw, max_bw),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.20, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
        }

    def fit(self, X: np.ndarray, coords: np.ndarray, y: np.ndarray):
        _, self.Cs = self._scale_fit(X, coords)
        F_tr = np.hstack([X, self.Cs])
        n = len(y)
        lr = float(self.params.get("learning_rate", 0.06))
        md = int(self.params.get("max_depth", 5))
        self.alpha = float(self.params.get("alpha_local", 0.45))
        self.bw_k = min(int(self.params.get("bw_neighbors", max(120, n // 4))), n)

        kw = dict(n_estimators=180, learning_rate=lr, max_depth=md, subsample=0.85, colsample_bytree=0.85, tree_method="hist", n_jobs=-1, random_state=self.random_state, verbosity=0)
        self.glob_xgb = (xgb.XGBRegressor if self.task_type == "regression" else xgb.XGBClassifier)(**kw)
        self.glob_xgb.fit(F_tr, y)

        n_anchors = min(25, max(6, n // 80))
        km = KMeans(n_clusters=n_anchors, n_init=5, random_state=self.random_state).fit(self.Cs)
        self.centers = km.cluster_centers_
        self.center_tree = cKDTree(self.centers)
        pt_tree = cKDTree(self.Cs)

        loc_kw = dict(n_estimators=70, learning_rate=lr, max_depth=max(3, md - 1), tree_method="hist", n_jobs=-1, random_state=self.random_state, verbosity=0)
        self.local_models = []
        for c_pt in self.centers:
            dists, idx = pt_tree.query(c_pt, k=self.bw_k)
            bw = max(float(dists[-1]), 1e-6)
            sw = np.exp(-0.5 * (dists / bw) ** 2)
            sub_y = y[idx]
            if self.task_type != "regression" and len(np.unique(sub_y)) < self.n_classes:
                self.local_models.append(None)
                continue
            m = (xgb.XGBRegressor if self.task_type == "regression" else xgb.XGBClassifier)(**loc_kw)
            m.fit(F_tr[idx], sub_y, sample_weight=sw)
            self.local_models.append(m)
        return self

    def predict(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        _, Cs_te = self._scale_transform(X, coords)
        F_te = np.hstack([X, Cs_te])
        p_glob = self.glob_xgb.predict(F_te)
        k_a = min(3, len(self.local_models))
        d_a, idx_a = self.center_tree.query(Cs_te, k=k_a)
        if k_a == 1:
            d_a, idx_a = d_a[:, None], idx_a[:, None]
        w_a = 1.0 / (d_a + 1e-4) ** 2
        w_a /= np.sum(w_a, axis=1, keepdims=True)
        all_p = np.column_stack([m.predict(F_te) if m is not None else p_glob for m in self.local_models])
        p_loc = np.sum(w_a * all_p[np.arange(len(F_te))[:, None], idx_a], axis=1)
        return self.alpha * p_loc + (1.0 - self.alpha) * p_glob

    def predict_proba(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        _, Cs_te = self._scale_transform(X, coords)
        F_te = np.hstack([X, Cs_te])
        p_glob = self.glob_xgb.predict_proba(F_te)
        k_a = min(3, len(self.local_models))
        d_a, idx_a = self.center_tree.query(Cs_te, k=k_a)
        if k_a == 1:
            d_a, idx_a = d_a[:, None], idx_a[:, None]
        w_a = 1.0 / (d_a + 1e-4) ** 2
        w_a /= np.sum(w_a, axis=1, keepdims=True)
        all_p = np.stack([m.predict_proba(F_te) if m is not None else p_glob for m in self.local_models], axis=0)
        p_loc = np.zeros_like(p_glob)
        for j in range(k_a):
            p_loc += w_a[:, j : j + 1] * all_p[idx_a[:, j], np.arange(len(F_te))]
        p = np.clip(self.alpha * p_loc + (1.0 - self.alpha) * p_glob, 1e-6, 1.0 - 1e-6)
        return p / np.sum(p, axis=1, keepdims=True)


class _SWNNModule(nn.Module):
    """
    Spatial Weighting Neural Network for GNNWR / GNNWLR (Du et al., 2020, IJGIS; Wang et al., 2024, JAG)
    and Dual-Branch Similarity-Geographically Weighted Network SGNNWR (Wang & Hong, 2026, IJGIS).
    """
    def __init__(self, dist_dim: int, attr_dim: int, p_plus_1: int, n_classes: int = 1, dual_branch: bool = False, hidden: int = 64):
        super().__init__()
        self.dual_branch = dual_branch
        self.p_plus_1 = p_plus_1
        self.n_classes = n_classes
        out_mult = p_plus_1 * n_classes

        self.geo_net = nn.Sequential(
            nn.Linear(dist_dim, hidden), nn.LayerNorm(hidden), nn.PReLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.PReLU(),
        )
        if dual_branch:
            self.attr_net = nn.Sequential(
                nn.Linear(attr_dim, hidden), nn.LayerNorm(hidden), nn.PReLU(),
                nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.PReLU(),
            )
            self.gate = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.Sigmoid())
        self.head = nn.Linear(hidden, out_mult)

    def forward(self, d_geo, x_attr, phi, base_beta):
        h_g = self.geo_net(d_geo)
        if self.dual_branch:
            h_a = self.attr_net(x_attr)
            g = self.gate(torch.cat([h_g, h_a], dim=-1))
            h = g * h_g + (1.0 - g) * h_a
        else:
            h = h_g
        # Spatial weight multiplier centered around 1.0: w(s) = 1 + tanh(head(h))
        w = 1.0 + torch.tanh(self.head(h))
        if self.n_classes == 1:
            return torch.sum(phi * (w * base_beta.unsqueeze(0)), dim=-1, keepdim=True)
        else:
            w = w.view(-1, self.p_plus_1, self.n_classes)
            return torch.einsum("np,npc->nc", phi, w * base_beta.unsqueeze(0))


class GNNWRModel(BaseGeoTabModel):
    """
    Geographically Neural Network Weighted Regression (Du et al., 2020, IJGIS) &
    Geographically Neural Network Weighted Logistic Regression (Wang et al., 2024, JAG) &
    Dual-Branch Similarity-Geographically Weighted Neural Network SGNNWR (Wang & Hong, 2026, IJGIS).
    """
    paradigm = "Spatially Explicit"
    family = "Spatial Deep Learning"

    def __init__(self, dual_branch: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.dual_branch = dual_branch

    @classmethod
    def suggest_params(cls, trial, task_type: str, n_samples: int, n_features: int) -> dict:
        return {
            "n_anchors": trial.suggest_categorical("n_anchors", [16, 32, 48]),
            "hidden": trial.suggest_categorical("hidden", [64, 128]),
            "lr": trial.suggest_float("lr", 8e-4, 5e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
        }

    def fit(self, X: np.ndarray, coords: np.ndarray, y: np.ndarray):
        torch.manual_seed(self.random_state)
        Xs, Cs = self._scale_fit(X, coords)
        n, p = Xs.shape
        n_anc = min(int(self.params.get("n_anchors", 32)), max(8, n // 5))
        km = KMeans(n_clusters=n_anc, n_init=5, random_state=self.random_state).fit(Cs)
        self.anchors = km.cluster_centers_
        self.d_scaler = StandardScaler()
        D_tr = self.d_scaler.fit_transform(cdist(Cs, self.anchors))

        Phi_tr = np.column_stack([np.ones(n), Xs])
        if self.task_type == "regression":
            self.y_mean = float(np.mean(y))
            self.y_std = max(float(np.std(y)), 1e-8)
            y_norm = (y - self.y_mean) / self.y_std
            ols = Ridge(alpha=1.0, fit_intercept=False).fit(Phi_tr, y_norm)
            base_beta = torch.tensor(ols.coef_, dtype=torch.float32, device=DEVICE)
            y_t = torch.tensor(y_norm, dtype=torch.float32, device=DEVICE).unsqueeze(1)
            n_cls = 1
        else:
            lr_m = LogisticRegression(C=1.0, max_iter=300).fit(Xs, y)
            if self.n_classes == 2:
                b0 = np.column_stack([-lr_m.intercept_ / 2, lr_m.intercept_ / 2])
                b1 = np.column_stack([-lr_m.coef_.T / 2, lr_m.coef_.T / 2])
            else:
                b0 = lr_m.intercept_[None, :]
                b1 = lr_m.coef_.T
            base_beta = torch.tensor(np.vstack([b0, b1]), dtype=torch.float32, device=DEVICE)
            y_t = torch.tensor(y, dtype=torch.long, device=DEVICE)
            n_cls = self.n_classes

        D_t = torch.tensor(D_tr, dtype=torch.float32, device=DEVICE)
        X_t = torch.tensor(Xs, dtype=torch.float32, device=DEVICE)
        Phi_t = torch.tensor(Phi_tr, dtype=torch.float32, device=DEVICE)

        hidden = int(self.params.get("hidden", 64))
        self.net = _SWNNModule(n_anc, p, p + 1, n_classes=n_cls, dual_branch=self.dual_branch, hidden=hidden).to(DEVICE)
        self.base_beta = nn.Parameter(base_beta)
        opt = torch.optim.AdamW(list(self.net.parameters()) + [self.base_beta], lr=float(self.params.get("lr", 2e-3)), weight_decay=float(self.params.get("weight_decay", 1e-4)))

        epochs = 50 if n < 3000 else 30
        bs = min(512, max(64, n // 10))
        self.net.train()
        for _ in range(epochs):
            perm = torch.randperm(n, device=DEVICE)
            for s in range(0, n, bs):
                idx = perm[s : s + bs]
                out = self.net(D_t[idx], X_t[idx], Phi_t[idx], self.base_beta)
                loss = F.mse_loss(out, y_t[idx]) if self.task_type == "regression" else F.cross_entropy(out, y_t[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.net.eval()
        return self

    def _forward_test(self, X: np.ndarray, coords: np.ndarray) -> torch.Tensor:
        Xs_te, Cs_te = self._scale_transform(X, coords)
        D_te = self.d_scaler.transform(cdist(Cs_te, self.anchors))
        Phi_te = np.column_stack([np.ones(len(Xs_te)), Xs_te])
        D_t = torch.tensor(D_te, dtype=torch.float32, device=DEVICE)
        X_t = torch.tensor(Xs_te, dtype=torch.float32, device=DEVICE)
        Phi_t = torch.tensor(Phi_te, dtype=torch.float32, device=DEVICE)
        with torch.no_grad():
            return self.net(D_t, X_t, Phi_t, self.base_beta)

    def predict(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        out = self._forward_test(X, coords).squeeze(1).cpu().numpy()
        return out * self.y_std + self.y_mean

    def predict_proba(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        logits = self._forward_test(X, coords)
        return F.softmax(logits, dim=-1).cpu().numpy()


class _GeoGATNet(nn.Module):
    """
    Spatial Graph Convolutional / Graph Attention Network for SRGCNN (Zhu et al., 2022) &
    GeoGAT (Jiao & Tao, 2025, TGIS).
    """
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 64, use_attention: bool = True):
        super().__init__()
        self.use_attention = use_attention
        self.self_fc1 = nn.Linear(in_dim, hidden)
        self.nbr_fc1 = nn.Linear(in_dim, hidden)
        self.edge_att1 = nn.Sequential(nn.Linear(in_dim * 2 + 3, 32), nn.SiLU(), nn.Linear(32, 1)) if use_attention else None
        self.norm1 = nn.LayerNorm(hidden)

        self.self_fc2 = nn.Linear(hidden, hidden)
        self.nbr_fc2 = nn.Linear(hidden, hidden)
        self.edge_att2 = nn.Sequential(nn.Linear(hidden * 2 + 3, 32), nn.SiLU(), nn.Linear(32, 1)) if use_attention else None
        self.norm2 = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, out_dim)

    def _agg(self, x_q, x_nbr, edge_feat, dist_w, self_fc, nbr_fc, att_net):
        # x_q: (B, D), x_nbr: (B, K, D), edge_feat: (B, K, 3), dist_w: (B, K)
        if self.use_attention and att_net is not None:
            q_rep = x_q.unsqueeze(1).expand_as(x_nbr)
            e_in = torch.cat([q_rep, x_nbr, edge_feat], dim=-1)
            logits = att_net(e_in).squeeze(-1) + torch.log(dist_w + 1e-6)
            alpha = F.softmax(logits, dim=-1)
        else:
            alpha = dist_w / torch.sum(dist_w, dim=-1, keepdim=True)
        agg = torch.einsum("bk,bkd->bd", alpha, nbr_fc(x_nbr))
        return self_fc(x_q) + agg

    def forward(self, x_q, x_nbr, edge_feat, dist_w):
        h_q = F.silu(self.norm1(self._agg(x_q, x_nbr, edge_feat, dist_w, self.self_fc1, self.nbr_fc1, self.edge_att1)))
        # Project neighbor representations through first layer too
        h_nbr = F.silu(self.norm1(self.self_fc1(x_nbr)))
        h_q2 = F.silu(self.norm2(h_q + self._agg(h_q, h_nbr, edge_feat, dist_w, self.self_fc2, self.nbr_fc2, self.edge_att2)))
        return self.head(h_q2)


class SpatialGNNModel(BaseGeoTabModel):
    """
    SRGCNN (Zhu et al., 2022, GeoInformatica) & GeoGAT (Jiao & Tao, 2025, TGIS).
    Inductive k-NN Spatial Graph Neural Network with distance-decay kernel weights (SRGCNN)
    or learned spatial-attribute graph attention (GeoGAT).
    """
    paradigm = "Spatially Explicit"
    family = "Spatial Deep Learning"

    def __init__(self, use_attention: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.use_attention = use_attention

    @classmethod
    def suggest_params(cls, trial, task_type: str, n_samples: int, n_features: int) -> dict:
        return {
            "k_neighbors": trial.suggest_int("k_neighbors", 8, 25),
            "hidden": trial.suggest_categorical("hidden", [64, 128]),
            "lr": trial.suggest_float("lr", 8e-4, 4e-3, log=True),
        }

    def _build_graph_tensors(self, Xs_q: np.ndarray, Cs_q: np.ndarray, is_train: bool):
        k = min(int(self.params.get("k_neighbors", 12)), len(self.Xs_ref) - 2)
        if is_train:
            d, idx = self.tree.query(Cs_q, k=k + 1)
            d, idx = d[:, 1:], idx[:, 1:]
        else:
            d, idx = self.tree.query(Cs_q, k=k)
        bw = np.maximum(d[:, -1:], 1e-5)
        dist_w = np.exp(-0.5 * (d / bw) ** 2)
        delta_c = self.Cs_ref[idx] - Cs_q[:, None, :]
        edge_feat = np.concatenate([delta_c, d[:, :, None]], axis=-1)
        # Append training-only neighbor target values as spatial context features
        X_nbr = np.concatenate([self.F_ref[idx], self.Y_ref_feat[idx]], axis=-1)
        # For query node, pad target channel with 0 (masked self-target)
        pad_q = np.zeros((len(Xs_q), self.Y_ref_feat.shape[1]), dtype=np.float64)
        X_q = np.hstack([Xs_q, Cs_q, pad_q])
        return (
            torch.tensor(X_q, dtype=torch.float32, device=DEVICE),
            torch.tensor(X_nbr, dtype=torch.float32, device=DEVICE),
            torch.tensor(edge_feat, dtype=torch.float32, device=DEVICE),
            torch.tensor(dist_w, dtype=torch.float32, device=DEVICE),
        )

    def fit(self, X: np.ndarray, coords: np.ndarray, y: np.ndarray):
        torch.manual_seed(self.random_state)
        self.Xs_ref, self.Cs_ref = self._scale_fit(X, coords)
        self.F_ref = np.hstack([self.Xs_ref, self.Cs_ref])
        self.tree = cKDTree(self.Cs_ref)
        n = len(y)

        if self.task_type == "regression":
            self.y_mean = float(np.mean(y))
            self.y_std = max(float(np.std(y)), 1e-8)
            y_norm = (y - self.y_mean) / self.y_std
            self.Y_ref_feat = y_norm[:, None]
            y_t = torch.tensor(y_norm, dtype=torch.float32, device=DEVICE).unsqueeze(1)
            out_dim = 1
        else:
            self.Y_ref_feat = np.eye(self.n_classes, dtype=np.float64)[y.astype(int)]
            y_t = torch.tensor(y, dtype=torch.long, device=DEVICE)
            out_dim = self.n_classes

        Xq_t, Xnbr_t, E_t, W_t = self._build_graph_tensors(self.Xs_ref, self.Cs_ref, is_train=True)
        in_dim = Xq_t.shape[1]
        hidden = int(self.params.get("hidden", 64))
        self.net = _GeoGATNet(in_dim, out_dim, hidden=hidden, use_attention=self.use_attention).to(DEVICE)
        opt = torch.optim.AdamW(self.net.parameters(), lr=float(self.params.get("lr", 2e-3)), weight_decay=1e-4)

        epochs = 45 if n < 3000 else 28
        bs = min(512, max(64, n // 10))
        self.net.train()
        for _ in range(epochs):
            perm = torch.randperm(n, device=DEVICE)
            for s in range(0, n, bs):
                b_idx = perm[s : s + bs]
                pred = self.net(Xq_t[b_idx], Xnbr_t[b_idx], E_t[b_idx], W_t[b_idx])
                loss = F.mse_loss(pred, y_t[b_idx]) if self.task_type == "regression" else F.cross_entropy(pred, y_t[b_idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.net.eval()
        return self

    def predict(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        Xs_te, Cs_te = self._scale_transform(X, coords)
        Xq_t, Xnbr_t, E_t, W_t = self._build_graph_tensors(Xs_te, Cs_te, is_train=False)
        with torch.no_grad():
            out = self.net(Xq_t, Xnbr_t, E_t, W_t).squeeze(1).cpu().numpy()
        return out * self.y_std + self.y_mean

    def predict_proba(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        Xs_te, Cs_te = self._scale_transform(X, coords)
        Xq_t, Xnbr_t, E_t, W_t = self._build_graph_tensors(Xs_te, Cs_te, is_train=False)
        with torch.no_grad():
            logits = self.net(Xq_t, Xnbr_t, E_t, W_t)
            return F.softmax(logits, dim=-1).cpu().numpy()


class _GeoAggregatorTransformer(nn.Module):
    """
    GeoAggregator: An Efficient Transformer Model for Geo-Spatial Tabular Data
    (Deng, Li & Wang, 2025, AAAI).
    Uses Rotary/Fourier positional encoding + Gaussian spatial bias in local self-/cross-attention
    between target point query and its k-NN spatial context sequence.
    """
    def __init__(self, x_dim: int, y_dim: int, out_dim: int, d_model: int = 64, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Sequential(nn.Linear(x_dim + 2, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.kv_proj = nn.Sequential(nn.Linear(x_dim + 2 + y_dim + 3, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model * 2))
        # Learnable per-head Gaussian spatial decay rate
        self.log_gamma = nn.Parameter(torch.linspace(-1.0, 1.0, n_heads))
        self.out_proj = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, out_dim),
        )

    def forward(self, x_q, ctx_seq, dist_sq):
        # x_q: (B, x_dim+2), ctx_seq: (B, K, x_dim+2+y_dim+3), dist_sq: (B, K)
        B, K, _ = ctx_seq.shape
        q_base = self.q_proj(x_q)  # (B, D)
        q = q_base.view(B, 1, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, 1, Dh)
        kv = self.kv_proj(ctx_seq).view(B, K, 2, self.n_heads, self.head_dim)
        k = kv[:, :, 0].transpose(1, 2)  # (B, H, K, Dh)
        v = kv[:, :, 1].transpose(1, 2)  # (B, H, K, Dh)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / np.sqrt(self.head_dim)  # (B, H, 1, K)
        gamma = F.softplus(self.log_gamma).view(1, self.n_heads, 1, 1)
        spatial_bias = -gamma * dist_sq.unsqueeze(1).unsqueeze(2)
        attn_weights = F.softmax(attn_scores + spatial_bias, dim=-1)
        ctx_agg = torch.matmul(attn_weights, v).transpose(1, 2).contiguous().view(B, self.d_model)
        return self.out_proj(torch.cat([q_base, ctx_agg], dim=-1))


class GeoAggregatorModel(BaseGeoTabModel):
    """GeoAggregator (Deng, Li & Wang, 2025, AAAI)."""
    paradigm = "Spatially Explicit"
    family = "Spatial Deep Learning"

    @classmethod
    def suggest_params(cls, trial, task_type: str, n_samples: int, n_features: int) -> dict:
        return {
            "k_context": trial.suggest_int("k_context", 16, 48),
            "d_model": trial.suggest_categorical("d_model", [64, 128]),
            "lr": trial.suggest_float("lr", 8e-4, 4e-3, log=True),
            "dropout": trial.suggest_float("dropout", 0.05, 0.25),
        }

    def _prepare_tensors(self, Xs_q: np.ndarray, Cs_q: np.ndarray, is_train: bool):
        k = min(int(self.params.get("k_context", 24)), len(self.Xs_ref) - 2)
        if is_train:
            d, idx = self.tree.query(Cs_q, k=k + 1)
            d, idx = d[:, 1:], idx[:, 1:]
        else:
            d, idx = self.tree.query(Cs_q, k=k)
        delta_c = self.Cs_ref[idx] - Cs_q[:, None, :]
        ctx = np.concatenate([self.Xs_ref[idx], self.Cs_ref[idx], self.Y_ref_feat[idx], delta_c, d[:, :, None]], axis=-1)
        xq = np.hstack([Xs_q, Cs_q])
        return (
            torch.tensor(xq, dtype=torch.float32, device=DEVICE),
            torch.tensor(ctx, dtype=torch.float32, device=DEVICE),
            torch.tensor(d ** 2, dtype=torch.float32, device=DEVICE),
        )

    def fit(self, X: np.ndarray, coords: np.ndarray, y: np.ndarray):
        torch.manual_seed(self.random_state)
        self.Xs_ref, self.Cs_ref = self._scale_fit(X, coords)
        self.tree = cKDTree(self.Cs_ref)
        n, p = self.Xs_ref.shape

        if self.task_type == "regression":
            self.y_mean = float(np.mean(y))
            self.y_std = max(float(np.std(y)), 1e-8)
            y_norm = (y - self.y_mean) / self.y_std
            self.Y_ref_feat = y_norm[:, None]
            y_t = torch.tensor(y_norm, dtype=torch.float32, device=DEVICE).unsqueeze(1)
            out_dim = 1
        else:
            self.Y_ref_feat = np.eye(self.n_classes, dtype=np.float64)[y.astype(int)]
            y_t = torch.tensor(y, dtype=torch.long, device=DEVICE)
            out_dim = self.n_classes

        Xq_t, Ctx_t, Dsq_t = self._prepare_tensors(self.Xs_ref, self.Cs_ref, is_train=True)
        d_model = int(self.params.get("d_model", 64))
        dropout = float(self.params.get("dropout", 0.1))
        self.net = _GeoAggregatorTransformer(p, self.Y_ref_feat.shape[1], out_dim, d_model=d_model, n_heads=4, dropout=dropout).to(DEVICE)
        opt = torch.optim.AdamW(self.net.parameters(), lr=float(self.params.get("lr", 2e-3)), weight_decay=1e-4)

        epochs = 45 if n < 3000 else 28
        bs = min(512, max(64, n // 10))
        self.net.train()
        for _ in range(epochs):
            perm = torch.randperm(n, device=DEVICE)
            for s in range(0, n, bs):
                b_idx = perm[s : s + bs]
                pred = self.net(Xq_t[b_idx], Ctx_t[b_idx], Dsq_t[b_idx])
                loss = F.mse_loss(pred, y_t[b_idx]) if self.task_type == "regression" else F.cross_entropy(pred, y_t[b_idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.net.eval()
        return self

    def predict(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        Xs_te, Cs_te = self._scale_transform(X, coords)
        preds = []
        for i in range(0, len(Xs_te), 1024):
            Xq_t, Ctx_t, Dsq_t = self._prepare_tensors(Xs_te[i : i + 1024], Cs_te[i : i + 1024], is_train=False)
            with torch.no_grad():
                preds.append(self.net(Xq_t, Ctx_t, Dsq_t).squeeze(1).cpu().numpy())
        return np.concatenate(preds) * self.y_std + self.y_mean

    def predict_proba(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        Xs_te, Cs_te = self._scale_transform(X, coords)
        probs = []
        for i in range(0, len(Xs_te), 1024):
            Xq_t, Ctx_t, Dsq_t = self._prepare_tensors(Xs_te[i : i + 1024], Cs_te[i : i + 1024], is_train=False)
            with torch.no_grad():
                probs.append(F.softmax(self.net(Xq_t, Ctx_t, Dsq_t), dim=-1).cpu().numpy())
        return np.vstack(probs)


class TabPFNGSAModel(BaseGeoTabModel):
    """
    TabPFN-GSA: TabPFN with Geospatial Sparse Attention / Localized Spatial In-Context Learning
    (Deng, Li & Wang, 2026, IJGIS).
    Injects geospatial inductive bias into pretrained TabPFN v2 by grouping test queries into
    contiguous spatial patches and constructing a hybrid spatial prompt combining:
      (a) k_local nearest spatial training neighbors around the patch, and
      (b) k_global anchor training points spanning the global domain,
    augmented with local spatial distance & spatial lag features.
    Scales TabPFN cleanly to arbitrarily large geospatial datasets (N > 10,000) while improving
    local spatial adaptation.
    """
    paradigm = "Spatially Explicit"
    family = "Spatial Foundation Model"

    @classmethod
    def suggest_params(cls, trial, task_type: str, n_samples: int, n_features: int) -> dict:
        return {
            "context_size": trial.suggest_categorical("context_size", [1024, 2048]),
            "local_ratio": trial.suggest_float("local_ratio", 0.65, 0.90),
        }

    def fit(self, X: np.ndarray, coords: np.ndarray, y: np.ndarray):
        self.Xs_tr, self.Cs_tr = self._scale_fit(X, coords)
        self.y_tr = np.asarray(y)
        self.tree = cKDTree(self.Cs_tr)
        return self

    def _run_gsa_inference(self, X: np.ndarray, coords: np.ndarray, proba: bool = False) -> np.ndarray:
        from tabpfn import TabPFNRegressor, TabPFNClassifier
        from tabpfn.constants import ModelVersion
        Xs_te, Cs_te = self._scale_transform(X, coords)
        n_tr = len(self.y_tr)
        n_te = len(Xs_te)
        ctx_sz = min(int(self.params.get("context_size", 1024)), n_tr)
        loc_ratio = float(self.params.get("local_ratio", 0.78))
        dev = "cuda" if torch.cuda.is_available() else "cpu"

        # Compute local k-NN target spatial lag feature for all train & test points
        k_lag = min(10, n_tr - 1)
        d_tr, idx_tr = self.tree.query(self.Cs_tr, k=k_lag + 1)
        w_tr = 1.0 / (d_tr[:, 1:] + 1e-3)
        w_tr /= np.sum(w_tr, axis=1, keepdims=True)

        d_te, idx_te = self.tree.query(Cs_te, k=k_lag)
        w_te = 1.0 / (d_te + 1e-3)
        w_te /= np.sum(w_te, axis=1, keepdims=True)

        if self.task_type == "regression":
            lag_tr = np.sum(w_tr * self.y_tr[idx_tr[:, 1:]], axis=1, keepdims=True)
            lag_te = np.sum(w_te * self.y_tr[idx_te], axis=1, keepdims=True)
        else:
            Y_oh = np.eye(self.n_classes)[self.y_tr.astype(int)]
            lag_tr = np.einsum("nk,nkc->nc", w_tr, Y_oh[idx_tr[:, 1:]])
            lag_te = np.einsum("nk,nkc->nc", w_te, Y_oh[idx_te])

        F_tr = np.hstack([self.Xs_tr, self.Cs_tr, lag_tr])
        F_te = np.hstack([Xs_te, Cs_te, lag_te])

        # Partition test set into contiguous spatial query patches
        n_patches = max(1, min(8, int(np.ceil(n_te / 300))))
        if n_patches == 1 or n_tr <= ctx_sz:
            patch_labels = np.zeros(n_te, dtype=int)
            patch_centers = [np.mean(Cs_te, axis=0)]
            n_patches = 1
        else:
            km = KMeans(n_clusters=n_patches, n_init=3, random_state=self.random_state).fit(Cs_te)
            patch_labels = km.labels_
            patch_centers = km.cluster_centers_

        rng = np.random.default_rng(self.random_state)
        out = np.zeros((n_te, self.n_classes), dtype=np.float64) if proba else np.zeros(n_te, dtype=np.float64)

        for p_id in range(n_patches):
            te_mask = patch_labels == p_id
            if not np.any(te_mask):
                continue
            if n_tr <= ctx_sz:
                ctx_idx = np.arange(n_tr)
            else:
                k_loc = int(ctx_sz * loc_ratio)
                _, loc_idx = self.tree.query(patch_centers[p_id], k=k_loc)
                loc_set = set(np.atleast_1d(loc_idx).tolist())
                rem = np.array([i for i in range(n_tr) if i not in loc_set], dtype=int)
                k_glob = min(len(rem), ctx_sz - len(loc_set))
                glob_idx = rng.choice(rem, size=k_glob, replace=False) if k_glob > 0 else np.array([], dtype=int)
                ctx_idx = np.concatenate([np.atleast_1d(loc_idx), glob_idx])

            sub_y = self.y_tr[ctx_idx]
            # Ensure all classes are represented in the classification context
            if self.task_type != "regression" and len(np.unique(sub_y)) < self.n_classes:
                for c_val in range(self.n_classes):
                    c_all = np.where(self.y_tr == c_val)[0]
                    if len(c_all) > 0:
                        ctx_idx = np.unique(np.concatenate([ctx_idx, c_all[:5]]))
                sub_y = self.y_tr[ctx_idx]

            if self.task_type == "regression":
                m = TabPFNRegressor.create_default_for_version(
                    ModelVersion.V2, n_estimators=4, device=dev,
                    memory_saving_mode=True, random_state=self.random_state
                )
                m.fit(F_tr[ctx_idx], sub_y)
                out[te_mask] = m.predict(F_te[te_mask])
            else:
                m = TabPFNClassifier.create_default_for_version(
                    ModelVersion.V2, n_estimators=4, device=dev,
                    memory_saving_mode=True, random_state=self.random_state
                )
                m.fit(F_tr[ctx_idx], sub_y)
                out[te_mask] = m.predict_proba(F_te[te_mask])
            del m
            if dev == "cuda":
                torch.cuda.empty_cache()

        return out

    def predict(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        return self._run_gsa_inference(X, coords, proba=False)

    def predict_proba(self, X: np.ndarray, coords: np.ndarray) -> np.ndarray:
        return self._run_gsa_inference(X, coords, proba=True)


# MODEL REGISTRY & FACTORY

MODEL_SPECS: dict[str, dict] = {
    # --- Paradigm I: General Tabular Models (12) ---
    "Linear_Aspatial":  {"cls": LinearModel,       "kw": {"use_coords": False}, "reg": True, "bin": True, "mc": True, "paradigm": "General Tabular", "family": "Classical Linear"},
    "Linear_Coord":     {"cls": LinearModel,       "kw": {"use_coords": True},  "reg": True, "bin": True, "mc": True, "paradigm": "General Tabular", "family": "Classical Linear"},
    "KNN_Coord":        {"cls": KNNCoordModel,     "kw": {},                    "reg": True, "bin": True, "mc": True, "paradigm": "General Tabular", "family": "Neighborhood"},
    "RF_Aspatial":      {"cls": RandomForestModel, "kw": {"use_coords": False}, "reg": True, "bin": True, "mc": True, "paradigm": "General Tabular", "family": "Tree Ensemble (Bagging)"},
    "RF_Coord":         {"cls": RandomForestModel, "kw": {"use_coords": True},  "reg": True, "bin": True, "mc": True, "paradigm": "General Tabular", "family": "Tree Ensemble (Bagging)"},
    "ExtraTrees_Coord": {"cls": RandomForestModel, "kw": {"use_coords": True, "extra_trees": True}, "reg": True, "bin": True, "mc": True, "paradigm": "General Tabular", "family": "Tree Ensemble (Bagging)"},
    "XGBoost_Aspatial": {"cls": XGBoostModel,      "kw": {"use_coords": False}, "reg": True, "bin": True, "mc": True, "paradigm": "General Tabular", "family": "Tree Ensemble (GBDT)"},
    "XGBoost_Coord":    {"cls": XGBoostModel,      "kw": {"use_coords": True},  "reg": True, "bin": True, "mc": True, "paradigm": "General Tabular", "family": "Tree Ensemble (GBDT)"},
    "LightGBM_Coord":   {"cls": LightGBMModel,     "kw": {},                    "reg": True, "bin": True, "mc": True, "paradigm": "General Tabular", "family": "Tree Ensemble (GBDT)"},
    "CatBoost_Coord":   {"cls": CatBoostModel,     "kw": {},                    "reg": True, "bin": True, "mc": True, "paradigm": "General Tabular", "family": "Tree Ensemble (GBDT)"},
    "MLP_Coord":        {"cls": MLPCoordModel,     "kw": {},                    "reg": True, "bin": True, "mc": True, "paradigm": "General Tabular", "family": "Deep Tabular"},
    "TabPFN_Coord":     {"cls": TabPFNCoordModel,  "kw": {},                    "reg": True, "bin": True, "mc": True, "paradigm": "General Tabular", "family": "Tabular Foundation Model"},

    # --- Paradigm II: Spatially Explicit Models (12) ---
    "GWR":              {"cls": GWRModel,            "kw": {},                         "reg": True, "bin": True,  "mc": True,  "paradigm": "Spatially Explicit", "family": "Local Linear / SVC"},
    "MGWR":             {"cls": MGWRModel,           "kw": {},                         "reg": True, "bin": False, "mc": False, "paradigm": "Spatially Explicit", "family": "Local Linear / SVC"},
    "SGWR":             {"cls": SGWRModel,           "kw": {},                         "reg": True, "bin": True,  "mc": True,  "paradigm": "Spatially Explicit", "family": "Local Linear / SVC"},
    "GWRBoost":         {"cls": GWRBoostModel,       "kw": {},                         "reg": True, "bin": False, "mc": False, "paradigm": "Spatially Explicit", "family": "Local Linear / SVC"},
    "GPBoost_Spatial":  {"cls": GPBoostSpatialModel, "kw": {},                         "reg": True, "bin": True,  "mc": True,  "paradigm": "Spatially Explicit", "family": "Spatial GP / Geostatistical"},
    "GGPR":             {"cls": GGPRModel,           "kw": {},                         "reg": True, "bin": False, "mc": False, "paradigm": "Spatially Explicit", "family": "Spatial GP / Geostatistical"},
    "GRF":              {"cls": GRFModel,            "kw": {},                         "reg": True, "bin": True,  "mc": True,  "paradigm": "Spatially Explicit", "family": "Spatial Tree Ensemble"},
    "GeoRF_Partition":  {"cls": GeoRFPartitionModel, "kw": {},                         "reg": True, "bin": True,  "mc": True,  "paradigm": "Spatially Explicit", "family": "Spatial Tree Ensemble"},
    "G_XGBoost":        {"cls": GXGBoostModel,       "kw": {},                         "reg": True, "bin": True,  "mc": True,  "paradigm": "Spatially Explicit", "family": "Spatial Tree Ensemble"},
    "GNNWR":            {"cls": GNNWRModel,          "kw": {"dual_branch": False},     "reg": True, "bin": True,  "mc": True,  "paradigm": "Spatially Explicit", "family": "Spatial Deep Learning"},
    "SGNNWR":           {"cls": GNNWRModel,          "kw": {"dual_branch": True},      "reg": True, "bin": True,  "mc": True,  "paradigm": "Spatially Explicit", "family": "Spatial Deep Learning"},
    "SRGCNN":           {"cls": SpatialGNNModel,     "kw": {"use_attention": False},   "reg": True, "bin": True,  "mc": True,  "paradigm": "Spatially Explicit", "family": "Spatial Deep Learning"},
    "GeoGAT":           {"cls": SpatialGNNModel,     "kw": {"use_attention": True},    "reg": True, "bin": True,  "mc": True,  "paradigm": "Spatially Explicit", "family": "Spatial Deep Learning"},
    "GeoAggregator":    {"cls": GeoAggregatorModel,  "kw": {},                         "reg": True, "bin": True,  "mc": True,  "paradigm": "Spatially Explicit", "family": "Spatial Deep Learning"},
    "TabPFN_GSA":       {"cls": TabPFNGSAModel,      "kw": {},                         "reg": True, "bin": True,  "mc": True,  "paradigm": "Spatially Explicit", "family": "Spatial Foundation Model"},
}


def get_models_for_task(task_type: str) -> list[str]:
    key = {"regression": "reg", "binary": "bin", "multiclass": "mc"}[task_type]
    return [name for name, spec in MODEL_SPECS.items() if spec[key]]


def instantiate_model(model_name: str, task_type: str, n_classes: int = 1, random_state: int = 42, **trial_params) -> BaseGeoTabModel:
    spec = MODEL_SPECS[model_name]
    kw = dict(spec["kw"])
    kw.update(trial_params)
    return spec["cls"](task_type=task_type, n_classes=n_classes, random_state=random_state, **kw)
