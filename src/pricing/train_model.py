"""
pricing/train_model.py
Train an XGBoost (or Random Forest / GradientBoosting) model to predict
supermarket item prices from structured metadata.

Usage:
    python -m src.pricing.train_model
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

# Try importing XGBoost; fall back gracefully
try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("[WARN] XGBoost not installed – falling back to GradientBoosting.")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from src.utils.helpers import setup_logger, load_config, ensure_dirs, extract_features

logger = setup_logger("train_model")


# ── Feature engineering ────────────────────────────────────────────────────────

def build_features(df: pd.DataFrame, cat_enc: LabelEncoder, brand_enc: LabelEncoder) -> np.ndarray:
    """Vectorised feature builder over the full dataframe."""
    rows = []
    for _, row in df.iterrows():
        feat = extract_features(
            category=str(row["category"]),
            brand=str(row["brand"]),
            weight_g=float(row.get("weight_g", 0) or 0),
            volume_ml=float(row.get("volume_ml", 0) or 0),
            is_organic=int(row.get("is_organic", 0) or 0),
            shelf_life_days=int(row.get("shelf_life_days", 30) or 30),
            category_encoder=cat_enc,
            brand_encoder=brand_enc,
        )
        rows.append(feat)
    return np.vstack(rows)


# ── Model selection ────────────────────────────────────────────────────────────

def get_model(model_type: str):
    if model_type == "xgboost" and XGBOOST_AVAILABLE:
        return XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1,
            reg_lambda=2,
            random_state=42,
            n_jobs=-1,
        )
    elif model_type == "random_forest":
        return RandomForestRegressor(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
    else:
        return GradientBoostingRegressor(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            random_state=42,
        )


# ── Main training routine ─────────────────────────────────────────────────────

def train(config_path: str = "config/config.yaml"):
    cfg = load_config(config_path)
    price_cfg = cfg["price_model"]
    paths = cfg["paths"]

    ensure_dirs(os.path.dirname(paths["price_model"]))

    # 1. Load data
    csv_path = paths["price_csv"]
    if not os.path.exists(csv_path):
        logger.error(f"Dataset not found: {csv_path}")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    logger.info(f"Loaded {len(df)} rows from {csv_path}")

    # 2. Clean & validate
    required_cols = {"category", "brand", "weight_g", "volume_ml",
                     "is_organic", "shelf_life_days", "price_inr"}
    missing = required_cols - set(df.columns)
    if missing:
        logger.error(f"Missing columns in CSV: {missing}")
        sys.exit(1)

    df = df.dropna(subset=["price_inr"])
    df["category"] = df["category"].str.lower().str.strip()
    df["brand"] = df["brand"].str.lower().str.strip()
    df["weight_g"] = df["weight_g"].fillna(0).astype(float)
    df["volume_ml"] = df["volume_ml"].fillna(0).astype(float)
    df["is_organic"] = df["is_organic"].fillna(0).astype(int)
    df["shelf_life_days"] = df["shelf_life_days"].fillna(30).astype(int)
    logger.info(f"After cleaning: {len(df)} rows")

    # 3. Encoders
    cat_enc = LabelEncoder().fit(df["category"])
    brand_enc = LabelEncoder().fit(df["brand"])

    # 4. Feature matrix + target
    X = build_features(df, cat_enc, brand_enc)
    y = df["price_inr"].values.astype(float)

    # 5. Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=price_cfg["test_size"],
        random_state=price_cfg["random_state"],
    )
    logger.info(f"Train: {len(X_train)} | Test: {len(X_test)}")

    # 6. Model
    model = get_model(price_cfg["model_type"])
    logger.info(f"Training {type(model).__name__}…")
    model.fit(X_train, y_train)

    # 7. Evaluation
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    logger.info(f"  MAE  : ₹{mae:.2f}")
    logger.info(f"  RMSE : ₹{rmse:.2f}")
    logger.info(f"  R²   : {r2:.4f}")

    # Cross-validation
    cv_scores = cross_val_score(model, X, y, cv=price_cfg["cv_folds"],
                                scoring="neg_mean_absolute_error")
    logger.info(f"  CV MAE: ₹{-cv_scores.mean():.2f} ± ₹{cv_scores.std():.2f}")

    # 8. Visualise predictions vs actual
    _plot_predictions(y_test, y_pred)

    # 9. Save artefacts
    joblib.dump(model, paths["price_model"])
    joblib.dump(cat_enc, paths["encoder_category"])
    joblib.dump(brand_enc, paths["encoder_brand"])
    logger.info(f"Saved model → {paths['price_model']}")
    logger.info(f"Saved encoders → {paths['encoder_category']}, {paths['encoder_brand']}")

    return {
        "mae": mae, "rmse": rmse, "r2": r2,
        "cv_mae_mean": -cv_scores.mean(),
        "cv_mae_std": cv_scores.std(),
    }


def _plot_predictions(y_true, y_pred):
    """Save a scatter plot of predicted vs actual prices."""
    os.makedirs("notebooks", exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y_true, y_pred, alpha=0.6, edgecolors="none", c="#4f7cff")
    lo, hi = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], "r--", lw=1.5, label="Perfect prediction")
    ax.set_xlabel("Actual Price (₹)")
    ax.set_ylabel("Predicted Price (₹)")
    ax.set_title("Price Model – Predicted vs Actual")
    ax.legend()
    plt.tight_layout()
    plt.savefig("notebooks/prediction_plot.png", dpi=120)
    plt.close()
    logger.info("Saved prediction plot → notebooks/prediction_plot.png")


if __name__ == "__main__":
    results = train()
    print("\n── Final Metrics ──────────────────────────────")
    print(f"  MAE  : ₹{results['mae']:.2f}")
    print(f"  RMSE : ₹{results['rmse']:.2f}")
    print(f"  R²   : {results['r2']:.4f}")
    print(f"  CV MAE: ₹{results['cv_mae_mean']:.2f} ± ₹{results['cv_mae_std']:.2f}")