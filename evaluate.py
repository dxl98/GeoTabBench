"""Aggregate benchmark logs into Elo leaderboards and non-parametric statistical tests."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT_DIR = Path(__file__).resolve().parent

Q_ALPHA_05 = {
    2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031,
    9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354,
    15: 3.391, 16: 3.426, 17: 3.458, 18: 3.489, 19: 3.517, 20: 3.544,
}


def load_logs(results_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(results_dir.glob("benchmark_*.jsonl")):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    if not rows:
        raise FileNotFoundError(f"No benchmark_*.jsonl logs found in {results_dir}")
    df = pd.DataFrame(rows)
    df = df[df["status"] == "ok"].drop_duplicates(
        subset=["dataset_id", "cv_scheme", "model_name"], keep="last"
    )
    return df.reset_index(drop=True)


def compute_elo(piv: pd.DataFrame, higher_is_better: bool = True, n_iter: int = 200) -> pd.Series:
    """Bradley-Terry Elo ratings centered at 1000."""
    models = list(piv.columns)
    m = len(models)
    wins = np.zeros((m, m), dtype=np.float64)
    games = np.zeros((m, m), dtype=np.float64)
    mat = piv.to_numpy(dtype=np.float64)

    for row in mat:
        for i in range(m):
            if not np.isfinite(row[i]):
                continue
            for j in range(i + 1, m):
                if not np.isfinite(row[j]):
                    continue
                games[i, j] += 1.0
                games[j, i] += 1.0
                diff = (row[i] - row[j]) if higher_is_better else (row[j] - row[i])
                if abs(diff) < 1e-6:
                    wins[i, j] += 0.5
                    wins[j, i] += 0.5
                elif diff > 0:
                    wins[i, j] += 1.0
                else:
                    wins[j, i] += 1.0

    theta = np.zeros(m, dtype=np.float64)
    for _ in range(n_iter):
        for i in range(m):
            w_i = np.sum(wins[i])
            denom = sum(
                games[i, j] / (np.exp(theta[i]) + np.exp(theta[j]))
                for j in range(m) if i != j and games[i, j] > 0
            )
            if denom > 0 and w_i > 0:
                theta[i] = np.log(w_i / denom)
        theta -= np.mean(theta)

    return pd.Series(1000.0 + (400.0 / np.log(10.0)) * theta, index=models)


def friedman_nemenyi(piv: pd.DataFrame, top_k: int = 12) -> dict[str, float]:
    """Compute global Friedman chi-square test and Nemenyi CD (alpha=0.05)."""
    complete = piv.dropna(axis=0, how="any")
    n_ds, n_models = complete.shape
    if n_ds < 3 or n_models < 2:
        return {"n_datasets": n_ds, "chi2": np.nan, "p_value": np.nan, "cd": np.nan}
    stat, pval = stats.friedmanchisquare(*[complete[c].to_numpy() for c in complete.columns])
    k = min(top_k, n_models)
    q_a = Q_ALPHA_05.get(k, 3.55 + 0.025 * (k - 20))
    cd = q_a * np.sqrt(k * (k + 1) / (6.0 * n_ds))
    return {"n_datasets": int(n_ds), "chi2": float(stat), "p_value": float(pval), "cd": float(cd)}


def holm_wilcoxon(piv: pd.DataFrame, top_models: list[str]) -> pd.DataFrame:
    """Pairwise two-sided Wilcoxon signed-rank tests with Holm-Bonferroni correction."""
    rows = []
    cols = [c for c in top_models if c in piv.columns]
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            m1, m2 = cols[i], cols[j]
            pair = piv[[m1, m2]].dropna()
            if len(pair) < 5:
                continue
            diff = pair[m1].to_numpy() - pair[m2].to_numpy()
            if np.allclose(diff, 0.0):
                continue
            _, p_raw = stats.wilcoxon(diff, alternative="two-sided")
            rows.append({
                "model_1": m1,
                "model_2": m2,
                "n_pairs": int(len(pair)),
                "median_diff": float(np.median(diff)),
                "p_raw": float(p_raw),
            })
    res = pd.DataFrame(rows)
    if res.empty:
        return res
    res = res.sort_values("p_raw").reset_index(drop=True)
    m_tests = len(res)
    p_holm = np.minimum(1.0, res["p_raw"].to_numpy() * (m_tests - np.arange(m_tests)))
    res["p_holm"] = np.maximum.accumulate(p_holm)
    return res


def summarize_regime(df: pd.DataFrame, task: str, cv: str, out_dir: Path):
    sub = df[(df["task_type"] == task) & (df["cv_scheme"] == cv)]
    if sub.empty:
        return
    metric = "oof_r2" if task == "regression" else "oof_roc_auc"
    piv = sub.pivot_table(index="dataset_id", columns="model_name", values=metric, aggfunc="mean")
    ranks = piv.rank(axis=1, ascending=False, method="average")

    agg = sub.groupby("model_name").agg(
        paradigm=("paradigm", "first"),
        family=("family", "first"),
        n_datasets=("dataset_id", "nunique"),
        median_metric=(metric, "median"),
        mean_metric=(metric, "mean"),
        train_time_s=("train_time_mean_s", "mean"),
        infer_time_s=("infer_time_mean_s", "mean"),
    )
    agg["mean_rank"] = ranks.mean(axis=0)
    agg["elo"] = compute_elo(piv, higher_is_better=True)
    agg["win_rate_pct"] = (ranks == ranks.min(axis=1).to_numpy()[:, None]).mean(axis=0) * 100.0
    if task == "regression" and "dsi_h_prob" in sub.columns:
        agg = agg.join(sub.groupby("model_name").agg(
            mean_morans_i=("morans_i_resid", "mean"),
            mean_dsi_prob=("dsi_h_prob", "mean"),
            mean_dg=("dg_score", "mean"),
            mean_sie=("sie", "mean"),
        ))
    elif "oof_log_loss" in sub.columns:
        agg = agg.join(sub.groupby("model_name").agg(
            mean_logloss=("oof_log_loss", "mean"),
            mean_f1=("oof_macro_f1", "mean"),
        ))

    agg = agg.sort_values("elo", ascending=False)
    agg.to_csv(out_dir / f"leaderboard_{task}_{cv}.csv")

    fn = friedman_nemenyi(piv)
    print(f"[{task}/{cv}] N={fn['n_datasets']} | Friedman chi2={fn['chi2']:.2f}, p={fn['p_value']:.2e}, CD={fn['cd']:.2f}")
    if task == "regression" and cv == "spatial":
        wil = holm_wilcoxon(piv, list(agg.index[:10]))
        wil.to_csv(out_dir / "wilcoxon_regression_spatial.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description="Aggregate GeoTabBench logs.")
    parser.add_argument("--results-dir", type=Path, default=ROOT_DIR / "results")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "results" / "summary")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = load_logs(args.results_dir)
    for task in ("regression", "binary", "multiclass"):
        for cv in ("random", "spatial"):
            summarize_regime(df, task, cv, args.output_dir)


if __name__ == "__main__":
    main()
