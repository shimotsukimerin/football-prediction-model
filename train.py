import argparse
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from config import FEATURES_CSV_PATH, MODELS_DIR
from src.features import ALL_FEATURE_COLS, CORE_FEATURE_COLS, build_feature_dataset
from src.models import (
    DualGoalModel,
    evaluate_predictions,
    make_gbdt_poisson_pipeline,
    make_poisson_pipeline,
)


def compute_sample_weights(df: pd.DataFrame, half_life_days: float = 365.0) -> np.ndarray:
    """Give higher weight to more recent matches using exponential time decay."""
    max_dt = pd.to_datetime(df["utc_time"], utc=True).max()
    age_days = (max_dt - pd.to_datetime(df["utc_time"], utc=True)).dt.total_seconds() / 86400.0
    weights = np.power(0.5, age_days.values / half_life_days)
    return weights / weights.mean()


def fit_dual_model(
    name: str,
    df_train: pd.DataFrame,
    feature_cols: list[str],
    factory,
    sample_weight: np.ndarray | None = None,
) -> DualGoalModel:
    m_home = factory()
    m_away = factory()
    fit_kwargs_h = {"model__sample_weight": sample_weight} if sample_weight is not None else {}
    fit_kwargs_a = {"model__sample_weight": sample_weight} if sample_weight is not None else {}

    m_home.fit(df_train[feature_cols], df_train["home_goals"].values, **fit_kwargs_h)
    m_away.fit(df_train[feature_cols], df_train["away_goals"].values, **fit_kwargs_a)
    return DualGoalModel(name=name, feature_cols=feature_cols, home_model=m_home, away_model=m_away)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build features, train, and evaluate football score models.")
    parser.add_argument(
        "--min-history",
        type=int,
        default=5,
        help="Minimum prior matches played by each team before including in train/eval (default: 5).",
    )
    parser.add_argument(
        "--test-frac",
        type=float,
        default=0.20,
        help="Chronological test split fraction (default: 0.20, i.e., latest 20%% of matches).",
    )
    parser.add_argument(
        "--half-life",
        type=float,
        default=365.0,
        help="Recency decay half-life in days for training sample weights (default: 365).",
    )
    args = parser.parse_args()

    print("=== 1. Building chronological feature dataset (zero data leakage) ===")
    df = build_feature_dataset()
    df.to_csv(FEATURES_CSV_PATH, index=False)
    print(f"  Built {len(df)} rows -> saved to {FEATURES_CSV_PATH}")

    # Filter out early cold-start matches where teams have too little history
    df_model = df[
        (df["home_history_len"] >= args.min_history) & (df["away_history_len"] >= args.min_history)
    ].copy()
    df_model = df_model.sort_values("utc_time").reset_index(drop=True)
    n_total = len(df_model)
    print(f"  Usable matches after warm-up (min_history={args.min_history}): {n_total}")

    if n_total < 100:
        raise RuntimeError(f"Not enough usable matches ({n_total}) to train reliably. Crawl more data first.")

    split_idx = int(n_total * (1.0 - args.test_frac))
    df_train = df_model.iloc[:split_idx].copy()
    df_test = df_model.iloc[split_idx:].copy()

    print(
        f"  Time split: Train = {len(df_train)} ({df_train['utc_time'].min()[:10]} -> {df_train['utc_time'].max()[:10]}) | "
        f"Test = {len(df_test)} ({df_test['utc_time'].min()[:10]} -> {df_test['utc_time'].max()[:10]})"
    )

    stats_cov = df_model["stats_fetched"].mean() * 100
    print(f"  Detailed FotMob stats coverage: {stats_cov:.1f}% of usable matches")

    weights_train = compute_sample_weights(df_train, half_life_days=args.half_life)
    y_h_test = df_test["home_goals"].values
    y_a_test = df_test["away_goals"].values

    results: list[dict] = []

    # Baseline: constant training averages
    base_h = np.full(len(df_test), df_train["home_goals"].mean())
    base_a = np.full(len(df_test), df_train["away_goals"].mean())
    base_metrics = evaluate_predictions(y_h_test, y_a_test, base_h, base_a)
    base_metrics["model"] = "baseline_mean"
    results.append(base_metrics)

    # Core candidate models: Poisson Regression vs tuned HistGradientBoosting (Poisson)
    candidates = [
        ("poisson", ALL_FEATURE_COLS, lambda: make_poisson_pipeline(alpha=0.2)),
        ("gbdt", ALL_FEATURE_COLS, lambda: make_gbdt_poisson_pipeline(random_state=42)),
    ]

    best_model: DualGoalModel | None = None
    best_score = float("inf")
    best_name = ""

    print("\n=== 2. Training & Evaluating Models (sorted by RPS) ===")
    for name, cols, factory in candidates:
        model = fit_dual_model(name, df_train, cols, factory, sample_weight=weights_train)
        lam_h, lam_a = model.predict(df_test)
        metrics = evaluate_predictions(y_h_test, y_a_test, lam_h, lam_a)
        metrics["model"] = name
        metrics["n_features"] = len(cols)
        results.append(metrics)
        if metrics["rps_outcome"] < best_score:
            best_score = metrics["rps_outcome"]
            best_name = name
            best_model = model

    # Pretty comparison table
    results_sorted = sorted(results, key=lambda r: r["rps_outcome"])
    print(
        f"\n{'Model':24s} | {'MAE':>6s} | {'RMSE':>6s} | {'LogLoss':>7s} | "
        f"{'RPS':>6s} | {'W/D/L%':>6s} | {'Exact%':>6s}"
    )
    print("-" * 78)
    for r in results_sorted:
        print(
            f"{r['model']:24s} | {r['mae_goals']:6.4f} | {r['rmse_goals']:6.4f} | "
            f"{r['log_loss_outcome']:7.4f} | {r['rps_outcome']:6.4f} | "
            f"{r['acc_outcome']*100:5.1f}% | {r['acc_exact_score']*100:5.1f}%"
        )

    # Remove stale model files and save only the core models + best_model.joblib
    for old_file in MODELS_DIR.glob("*.joblib"):
        old_file.unlink()

    print(f"\n  Refitting and saving core models on all {len(df_model)} usable matches...")
    weights_all = compute_sample_weights(df_model, half_life_days=args.half_life)
    saved_models: list[str] = []
    for name, cols, factory in candidates:
        fitted = fit_dual_model(name, df_model, cols, factory, sample_weight=weights_all)
        path = MODELS_DIR / f"{name}.joblib"
        joblib.dump(fitted, path)
        saved_models.append(name)
        if name == best_name:
            joblib.dump(fitted, MODELS_DIR / "best_model.joblib")

    print(f"  Best model on test set (lowest RPS): {best_name} (RPS={best_score:.4f})")

    meta = {
        "best_model": best_name,
        "available_models": saved_models,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "n_train": len(df_train),
        "n_test": len(df_test),
        "n_total_refit": len(df_model),
        "metrics": results_sorted,
    }
    meta_path = MODELS_DIR / "metrics.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  Saved {len(saved_models)} models -> {MODELS_DIR}")
    print(f"  Saved best model -> {MODELS_DIR / 'best_model.joblib'}")
    print(f"  Saved metrics -> {meta_path}")


if __name__ == "__main__":
    main()
