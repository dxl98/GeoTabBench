"""Run GeoTabBench benchmark under paired 5-fold random and spatial block CV."""
from __future__ import annotations
import argparse
import gc
import json
import os
from pathlib import Path
import time
import tracemalloc
import warnings
import numpy as np
import optuna
import pandas as pd
import torch

from geotabbench.metrics import (
    compute_classification_metrics,
    compute_regression_metrics,
    compute_spatial_diagnostics,
    precompute_spatial_context,
)
from geotabbench.models import MODEL_SPECS, get_models_for_task, instantiate_model
from geotabbench.spatial_cv import iter_folds, make_random_folds, make_spatial_block_folds

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent

FAST_MODELS = {
    "Linear_Aspatial", "Linear_Coord", "KNN_Coord", "RF_Aspatial", "RF_Coord",
    "ExtraTrees_Coord", "XGBoost_Aspatial", "XGBoost_Coord", "LightGBM_Coord",
    "CatBoost_Coord", "GWR", "SGWR", "GWRBoost", "GPBoost_Spatial", "GGPR",
}
GPU_MODELS = {
    "MLP_Coord", "TabPFN_Coord", "GNNWR", "SGNNWR", "SRGCNN",
    "GeoGAT", "GeoAggregator", "TabPFN_GSA",
}
FOUNDATION_MODELS = {"TabPFN_Coord", "TabPFN_GSA"}


def get_hpo_budget(model_name: str, n_samples: int) -> tuple[int, float]:
    """Return (n_trials, timeout_sec) per outer fold for Optuna TPE."""
    if model_name in FOUNDATION_MODELS:
        return (1, 15.0)
    if model_name in FAST_MODELS:
        return (4, 6.0) if n_samples > 6000 else (6, 6.0)
    return (2, 7.0) if n_samples > 6000 else (4, 6.0)


def load_dataset(data_dir: Path, dataset_id: str, task_type: str, fmt: str = "auto"):
    """Load a standardized dataset table from parquet or csv."""
    pq_path = data_dir / "parquet" / task_type / f"{dataset_id}.parquet"
    csv_path = data_dir / "csv" / task_type / f"{dataset_id}.csv"

    if fmt == "parquet" or (fmt == "auto" and pq_path.exists()):
        df = pd.read_parquet(pq_path)
    elif csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        raise FileNotFoundError(f"Dataset not found: {dataset_id} ({task_type})")

    feat_cols = [
        c for c in df.columns
        if c.startswith("f") and "_" in c and c not in ("fold_random", "fold_spatial")
    ]
    X = df[feat_cols].to_numpy(dtype=np.float64)
    coords = df[["coord_x", "coord_y"]].to_numpy(dtype=np.float64)
    y = df["target"].to_numpy(dtype=np.float64 if task_type == "regression" else np.int32)
    f_rand = df["fold_random"].to_numpy(dtype=np.int32)
    f_spat = df["fold_spatial"].to_numpy(dtype=np.int32)
    n_classes = 1 if task_type == "regression" else int(len(np.unique(y)))
    return X, coords, y, f_rand, f_spat, n_classes


def nested_hpo_fold(
    model_name: str,
    task_type: str,
    n_classes: int,
    X_tr: np.ndarray,
    C_tr: np.ndarray,
    y_tr: np.ndarray,
    cv_scheme: str,
    seed: int,
) -> tuple[dict, float]:
    """Nested Optuna TPE search inside an outer training fold."""
    n_trials, timeout_s = get_hpo_budget(model_name, len(y_tr))
    if n_trials <= 1:
        return {}, 0.0

    t0 = time.perf_counter()
    if cv_scheme == "spatial":
        inner_folds = make_spatial_block_folds(C_tr, y_tr, task_type, n_splits=5, random_state=seed)
    else:
        inner_folds = make_random_folds(y_tr, task_type, n_splits=5, random_state=seed)

    in_va_mask = inner_folds == 0
    in_tr_mask = ~in_va_mask
    if task_type != "regression" and (
        len(np.unique(y_tr[in_tr_mask])) < n_classes
        or len(np.unique(y_tr[in_va_mask])) < n_classes
    ):
        inner_folds = make_random_folds(y_tr, task_type, n_splits=5, random_state=seed)
        in_va_mask = inner_folds == 0
        in_tr_mask = ~in_va_mask

    Xi_tr, Ci_tr, yi_tr = X_tr[in_tr_mask], C_tr[in_tr_mask], y_tr[in_tr_mask]
    Xi_va, Ci_va, yi_va = X_tr[in_va_mask], C_tr[in_va_mask], y_tr[in_va_mask]
    cls = MODEL_SPECS[model_name]["cls"]

    def objective(trial):
        params = cls.suggest_params(trial, task_type, len(yi_tr), Xi_tr.shape[1])
        try:
            m = instantiate_model(model_name, task_type, n_classes=n_classes, random_state=seed, **params)
            m.fit(Xi_tr, Ci_tr, yi_tr)
            if task_type == "regression":
                pred = m.predict(Xi_va, Ci_va)
                val = compute_regression_metrics(yi_va, pred)["rmse"]
                return val if np.isfinite(val) else 1e12
            prob = m.predict_proba(Xi_va, Ci_va)
            val = compute_classification_metrics(yi_va, prob, task_type, n_classes)["log_loss"]
            return val if np.isfinite(val) else 1e6
        except Exception:
            return 1e12

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, timeout=timeout_s, catch=(Exception,))
    hpo_time = time.perf_counter() - t0
    completed_ok = [
        t for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None and t.value < 1e11
    ]
    return (study.best_params if completed_ok else {}), hpo_time


def evaluate_one(
    dataset_id: str,
    task_type: str,
    cv_scheme: str,
    model_name: str,
    X: np.ndarray,
    coords: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    n_classes: int,
    spatial_ctx: dict | None = None,
    enable_hpo: bool = True,
    oof_dir: Path | None = None,
) -> dict:
    n = len(y)
    oof_pred = np.zeros(n, dtype=np.float64) if task_type == "regression" else np.zeros((n, n_classes), dtype=np.float64)
    fold_metrics = []
    train_times, infer_times, hpo_times = [], [], []
    peak_rams, peak_vrams = [], []
    status, err_msg = "ok", ""

    for k, tr_idx, va_idx in iter_folds(folds, n_splits=5):
        X_tr, C_tr, y_tr = X[tr_idx], coords[tr_idx], y[tr_idx]
        X_va, C_va, y_va = X[va_idx], coords[va_idx], y[va_idx]

        if task_type != "regression" and len(np.unique(y_tr)) < n_classes:
            status = "failed"
            err_msg = f"Fold {k} missing class in training split"
            break

        try:
            if enable_hpo:
                best_params, hpo_t = nested_hpo_fold(
                    model_name, task_type, n_classes, X_tr, C_tr, y_tr, cv_scheme, seed=42 + k
                )
            else:
                best_params, hpo_t = {}, 0.0
            hpo_times.append(hpo_t)

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            tracemalloc.start()

            m = instantiate_model(model_name, task_type, n_classes=n_classes, random_state=42 + k, **best_params)
            t_tr0 = time.perf_counter()
            m.fit(X_tr, C_tr, y_tr)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_tr = time.perf_counter() - t_tr0

            t_in0 = time.perf_counter()
            pred = m.predict(X_va, C_va) if task_type == "regression" else m.predict_proba(X_va, C_va)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_in = time.perf_counter() - t_in0

            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_vram = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else 0.0

            train_times.append(t_tr)
            infer_times.append(t_in)
            peak_rams.append(peak_bytes / (1024 * 1024))
            peak_vrams.append(peak_vram)

            oof_pred[va_idx] = pred
            fm = (
                compute_regression_metrics(y_va, pred)
                if task_type == "regression"
                else compute_classification_metrics(y_va, pred, task_type, n_classes)
            )
            fold_metrics.append(fm)
            del m
        except Exception as e:
            if tracemalloc.is_tracing():
                tracemalloc.stop()
            status = "failed"
            err_msg = f"Fold {k}: {type(e).__name__}: {str(e)[:200]}"
            break

    spec = MODEL_SPECS[model_name]
    rec = {
        "dataset_id": dataset_id,
        "task_type": task_type,
        "cv_scheme": cv_scheme,
        "model_name": model_name,
        "paradigm": spec["paradigm"],
        "family": spec["family"],
        "n_samples": int(n),
        "n_features": int(X.shape[1]),
        "n_classes": int(n_classes),
        "status": status,
        "error": err_msg,
        "train_time_mean_s": round(float(np.mean(train_times)), 4) if train_times else np.nan,
        "infer_time_mean_s": round(float(np.mean(infer_times)), 4) if infer_times else np.nan,
        "hpo_time_mean_s": round(float(np.mean(hpo_times)), 4) if hpo_times else np.nan,
        "peak_ram_mb": round(float(np.max(peak_rams)), 2) if peak_rams else np.nan,
        "peak_vram_mb": round(float(np.max(peak_vrams)), 2) if peak_vrams else np.nan,
    }

    if status == "ok":
        if task_type == "regression":
            oof_m = compute_regression_metrics(y, oof_pred)
            for mk, mv in oof_m.items():
                rec[f"oof_{mk}"] = round(float(mv), 6)
                vals = [f[mk] for f in fold_metrics]
                rec[f"fold_mean_{mk}"] = round(float(np.nanmean(vals)), 6)
                rec[f"fold_std_{mk}"] = round(float(np.nanstd(vals)), 6)
            sp_diag = compute_spatial_diagnostics(y, oof_pred, coords, precomputed=spatial_ctx)
            for sk, sv in sp_diag.items():
                rec[sk] = round(float(sv), 6)
        else:
            oof_m = compute_classification_metrics(y, oof_pred, task_type, n_classes)
            for mk, mv in oof_m.items():
                rec[f"oof_{mk}"] = round(float(mv), 6)
                vals = [f[mk] for f in fold_metrics]
                rec[f"fold_mean_{mk}"] = round(float(np.nanmean(vals)), 6)
                rec[f"fold_std_{mk}"] = round(float(np.nanstd(vals)), 6)

        if oof_dir is not None:
            oof_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                oof_dir / f"{dataset_id}__{cv_scheme}__{model_name}.npz",
                oof_pred=oof_pred.astype(np.float32),
            )

    return rec


def load_completed_keys(res_dir: Path) -> set[tuple[str, str, str]]:
    done = set()
    if not res_dir.exists():
        return done
    for path in res_dir.glob("benchmark_*.jsonl"):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                    if r.get("status") == "ok":
                        done.add((r["dataset_id"], r["cv_scheme"], r["model_name"]))
                except Exception:
                    pass
    return done


def main():
    parser = argparse.ArgumentParser(description="Run GeoTabBench benchmark.")
    parser.add_argument("--data-dir", type=Path, default=ROOT_DIR / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "results")
    parser.add_argument("--format", choices=["auto", "parquet", "csv"], default="auto")
    parser.add_argument("--tasks", nargs="+", default=["regression", "binary", "multiclass"])
    parser.add_argument("--cv", nargs="+", default=["random", "spatial"])
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--device-group", choices=["all", "cpu", "gpu"], default="all")
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--no-hpo", action="store_true")
    parser.add_argument("--save-oof", action="store_true")
    parser.add_argument("--log-name", default="benchmark_runs.jsonl")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    oof_dir = (args.output_dir / "oof_preds") if args.save_oof else None
    log_path = args.output_dir / args.log_name

    reg = pd.read_csv(args.data_dir / "metadata" / "dataset_registry.csv")
    reg = reg[reg["task_type"].isin(args.tasks)].reset_index(drop=True)
    if args.datasets:
        reg = reg[reg["dataset_id"].isin(args.datasets)].reset_index(drop=True)
    reg = reg.sort_values(["n_samples", "task_type"]).reset_index(drop=True)

    done = load_completed_keys(args.output_dir)
    print(f"Datasets: {len(reg)} | device={args.device_group} | completed={len(done)} | CUDA={torch.cuda.is_available()}", flush=True)

    t0 = time.perf_counter()
    completed_now = 0

    for d_idx, row in reg.iterrows():
        did, ttype = row["dataset_id"], row["task_type"]
        X, coords, y, f_rand, f_spat, n_classes = load_dataset(args.data_dir, did, ttype, fmt=args.format)
        spatial_ctx = precompute_spatial_context(y, coords) if ttype == "regression" else None
        models_list = args.models if args.models else get_models_for_task(ttype)
        if args.device_group == "gpu":
            models_list = [m for m in models_list if m in GPU_MODELS]
        elif args.device_group == "cpu":
            models_list = [m for m in models_list if m not in GPU_MODELS]

        for cv_scheme in args.cv:
            folds = f_rand if cv_scheme == "random" else f_spat
            for mname in models_list:
                if mname not in MODEL_SPECS:
                    continue
                tkey = {"regression": "reg", "binary": "bin", "multiclass": "mc"}[ttype]
                if not MODEL_SPECS[mname][tkey] or (did, cv_scheme, mname) in done:
                    continue

                rec = evaluate_one(
                    did, ttype, cv_scheme, mname, X, coords, y, folds, n_classes,
                    spatial_ctx=spatial_ctx, enable_hpo=(not args.no_hpo), oof_dir=oof_dir,
                )
                with open(log_path, "a", encoding="utf-8") as lf:
                    lf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done.add((did, cv_scheme, mname))
                completed_now += 1

                if rec["status"] == "ok":
                    if ttype == "regression":
                        s = f"R2={rec['oof_r2']:+.3f} RMSE={rec['oof_rmse']:.3f} DSI={rec['dsi_h_prob']:.3f} DG={rec['dg_score']:.3f} SIE={rec['sie']:.3f}"
                    else:
                        s = f"AUC={rec['oof_roc_auc']:.3f} LL={rec['oof_log_loss']:.3f} F1={rec['oof_macro_f1']:.3f}"
                    print(f"[{d_idx+1:2d}/{len(reg)}] {did:28s} | {cv_scheme:7s} | {mname:16s} | {s}", flush=True)
                else:
                    print(f"[{d_idx+1:2d}/{len(reg)}] {did:28s} | {cv_scheme:7s} | {mname:16s} | FAILED: {rec['error']}", flush=True)

    print(f"Finished {completed_now} runs in {(time.perf_counter() - t0)/60:.1f} min -> {log_path}", flush=True)


if __name__ == "__main__":
    main()
