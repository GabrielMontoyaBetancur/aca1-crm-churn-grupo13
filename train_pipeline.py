import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

SEED = 42
NUM_COLS = [
    "recency_days", "frequency_orders", "monetary_total",
    "avg_ticket", "delivery_delay_days", "review_score_mean", "lead_conversion_days"
]
CAT_COLS = ["lead_origin", "payment_type_main", "customer_state"]


def build_preprocessor() -> ColumnTransformer:
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler())
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUM_COLS),
        ("cat", cat_pipe, CAT_COLS)
    ])


def find_optimal_threshold(y_true: np.ndarray, y_proba: np.ndarray,
                           margin_usd: float = 85.0, campaign_cost: float = 12.0) -> tuple[float, float]:
    best_tau, best_profit = 0.50, -np.inf
    for tau in np.arange(0.15, 0.76, 0.01):
        preds = (y_proba >= tau).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
        profit = tp * (margin_usd - campaign_cost) - fp * campaign_cost
        if profit > best_profit:
            best_profit = float(profit)
            best_tau = float(round(tau, 2))
    return best_tau, best_profit


def train_and_compare(df: pd.DataFrame, target_col: str = "churn_flag") -> pd.DataFrame:
    os.makedirs("artifacts", exist_ok=True)
    X = df[NUM_COLS + CAT_COLS]
    y = df[target_col].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )

    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000, C=1.0, class_weight="balanced", random_state=SEED
        ),
        "lightgbm": HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.03, max_leaf_nodes=31, random_state=SEED
        ),
        "mlp_neural_net": MLPClassifier(
            hidden_layer_sizes=(128, 64, 32), activation="relu",
            alpha=1e-3, batch_size=256, early_stopping=True,
            validation_fraction=0.15, random_state=SEED
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    summary = []

    for name, clf in models.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", clf)])
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc").mean()
        pipe.fit(X_train, y_train)

        proba = pipe.predict_proba(X_test)[:, 1]
        opt_tau, net_profit = find_optimal_threshold(y_test.to_numpy(), proba)
        preds = (proba >= 0.38).astype(int)

        summary.append({
            "Modelo": name,
            "CV_ROC_AUC": round(float(cv_auc), 4),
            "ROC_AUC": round(float(roc_auc_score(y_test, proba)), 4),
            "PR_AUC": round(float(average_precision_score(y_test, proba)), 4),
            "F1_038": round(float(f1_score(y_test, preds)), 4),
            "Recall_038": round(float(recall_score(y_test, preds)), 4),
            "Umbral_Opt": opt_tau,
            "Beneficio_Neto_USD": round(net_profit, 2),
        })
        joblib.dump(pipe, f"artifacts/{name}.joblib")

    metrics_df = pd.DataFrame(summary)
    metrics_df.to_csv("artifacts/model_comparison.csv", index=False)
    with open("artifacts/metadata.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return metrics_df


def generate_synthetic_olist_crm(n_rows: int = 2000, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    origins = ["organic_search", "paid_search", "social", "email", "direct", "organic_untracked"]
    payments = ["credit_card", "boleto", "voucher", "debit_card"]
    states = ["SP", "RJ", "MG", "RS", "PR", "BA", "SC"]

    recency = rng.integers(1, 365, size=n_rows)
    frequency = rng.integers(1, 15, size=n_rows)
    avg_ticket = np.round(rng.lognormal(mean=4.2, sigma=0.65, size=n_rows), 2)
    monetary = np.round(avg_ticket * frequency, 2)
    delay = np.round(rng.normal(loc=2.0, scale=6.0, size=n_rows), 1)
    review = np.clip(np.round(rng.normal(loc=4.0, scale=1.0, size=n_rows), 1), 1.0, 5.0)
    lead_days = rng.integers(0, 90, size=n_rows)

    logit = (
        -1.6
        + 0.008 * recency
        - 0.14 * frequency
        + 0.06 * delay
        - 0.45 * (review - 3.5)
    )
    prob_churn = 1 / (1 + np.exp(-logit))
    churn_flag = (rng.random(n_rows) < prob_churn).astype(int)

    return pd.DataFrame({
        "recency_days": recency,
        "frequency_orders": frequency,
        "monetary_total": monetary,
        "avg_ticket": avg_ticket,
        "delivery_delay_days": delay,
        "review_score_mean": review,
        "lead_conversion_days": lead_days,
        "lead_origin": rng.choice(origins, size=n_rows),
        "payment_type_main": rng.choice(payments, size=n_rows, p=[0.72, 0.18, 0.05, 0.05]),
        "customer_state": rng.choice(states, size=n_rows, p=[0.42, 0.15, 0.13, 0.08, 0.08, 0.08, 0.06]),
        "churn_flag": churn_flag,
    })


if __name__ == "__main__":
    df_synth = generate_synthetic_olist_crm()
    df_synth.to_csv("olist_crm_demo.csv", index=False)
    res = train_and_compare(df_synth)
    print(res.to_string(index=False))
