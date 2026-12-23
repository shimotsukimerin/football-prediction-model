from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import poisson
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import MAX_GOALS


def score_probability_matrix(lam_home: float, lam_away: float, max_goals: int = MAX_GOALS) -> np.ndarray:
    """Return (max_goals+1, max_goals+1) matrix where M[i, j] = P(H=i, A=j)."""
    lam_h = float(np.clip(lam_home, 0.05, 6.0))
    lam_a = float(np.clip(lam_away, 0.05, 6.0))
    p_h = poisson.pmf(np.arange(max_goals + 1), lam_h)
    p_a = poisson.pmf(np.arange(max_goals + 1), lam_a)
    mat = np.outer(p_h, p_a)
    mat /= mat.sum()
    return mat


def derive_match_probabilities(lam_home: float, lam_away: float, max_goals: int = MAX_GOALS, top_k: int = 5) -> dict[str, Any]:
    mat = score_probability_matrix(lam_home, lam_away, max_goals=max_goals)
    p_home = float(np.tril(mat, k=-1).sum())
    p_draw = float(np.trace(mat))
    p_away = float(np.triu(mat, k=1).sum())

    flat_idx = np.argsort(mat.ravel())[::-1][:top_k]
    top_scores = []
    for f in flat_idx:
        i, j = divmod(int(f), max_goals + 1)
        top_scores.append({"score": f"{i}-{j}", "prob": float(mat[i, j])})

    return {
        "lambda_home": float(lam_home),
        "lambda_away": float(lam_away),
        "p_home": p_home,
        "p_draw": p_draw,
        "p_away": p_away,
        "top_scores": top_scores,
    }


def ranked_probability_score(p_h: float, p_d: float, p_a: float, y_h: int, y_a: int) -> float:
    """RPS for match outcome (Home Win / Draw / Away Win), lower is better."""
    o_h = 1.0 if y_h > y_a else 0.0
    o_d = 1.0 if y_h == y_a else 0.0
    cdf_p1, cdf_p2 = p_h, p_h + p_d
    cdf_o1, cdf_o2 = o_h, o_h + o_d
    return 0.5 * ((cdf_p1 - cdf_o1) ** 2 + (cdf_p2 - cdf_o2) ** 2)


def evaluate_predictions(
    y_home: np.ndarray,
    y_away: np.ndarray,
    lam_home: np.ndarray,
    lam_away: np.ndarray,
) -> dict[str, float]:
    n = len(y_home)
    lam_h = np.clip(lam_home, 0.05, 6.0)
    lam_a = np.clip(lam_away, 0.05, 6.0)

    mae = float(0.5 * (np.mean(np.abs(y_home - lam_h)) + np.mean(np.abs(y_away - lam_a))))
    rmse = float(np.sqrt(0.5 * (np.mean((y_home - lam_h) ** 2) + np.mean((y_away - lam_a) ** 2))))

    correct_outcome = 0
    correct_exact = 0
    log_loss_sum = 0.0
    rps_sum = 0.0

    for i in range(n):
        yh, ya = int(y_home[i]), int(y_away[i])
        res = derive_match_probabilities(lam_h[i], lam_a[i], top_k=1)
        probs = [res["p_home"], res["p_draw"], res["p_away"]]
        pred_cls = int(np.argmax(probs))
        true_cls = 0 if yh > ya else (1 if yh == ya else 2)
        if pred_cls == true_cls:
            correct_outcome += 1
        log_loss_sum += -np.log(max(probs[true_cls], 1e-6))
        rps_sum += ranked_probability_score(probs[0], probs[1], probs[2], yh, ya)

        if res["top_scores"][0]["score"] == f"{yh}-{ya}":
            correct_exact += 1

    return {
        "n_matches": n,
        "mae_goals": round(mae, 4),
        "rmse_goals": round(rmse, 4),
        "acc_outcome": round(correct_outcome / n, 4),
        "log_loss_outcome": round(log_loss_sum / n, 4),
        "rps_outcome": round(rps_sum / n, 4),
        "acc_exact_score": round(correct_exact / n, 4),
    }


def make_poisson_pipeline(alpha: float = 1.0) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", PoissonRegressor(alpha=alpha, max_iter=1000)),
        ]
    )


def make_gbdt_poisson_pipeline(random_state: int = 42) -> Pipeline:
    # Shallow regularized additive trees (stumps) prevent overfitting noisy football goals;
    # HistGradientBoostingRegressor handles NaN values natively without median imputation.
    return Pipeline(
        [
            (
                "model",
                HistGradientBoostingRegressor(
                    loss="poisson",
                    learning_rate=0.03,
                    max_depth=1,
                    max_iter=400,
                    min_samples_leaf=60,
                    l2_regularization=20.0,
                    max_features=0.5,
                    random_state=random_state,
                ),
            ),
        ]
    )


@dataclass
class DualGoalModel:
    name: str
    feature_cols: list[str]
    home_model: Any
    away_model: Any

    def predict(self, X) -> tuple[np.ndarray, np.ndarray]:
        lam_h = np.clip(self.home_model.predict(X[self.feature_cols]), 0.1, 5.5)
        lam_a = np.clip(self.away_model.predict(X[self.feature_cols]), 0.1, 5.5)
        return lam_h, lam_a
