"""
pricing/predict_price.py
Load the trained price model and predict the price of one or more items.
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from src.utils.helpers import (
    setup_logger, load_config, extract_features,
    round_currency, category_base_price,
)

logger = setup_logger("predict_price")

# Cached model objects (loaded once)
_model = None
_cat_enc = None
_brand_enc = None
_price_lookup: dict = {}   # name → price from CSV
_df: pd.DataFrame = None   # full CSV for fuzzy search


def _load_artifacts(cfg: dict):
    """Load ML model, encoders, and CSV price table (idempotent)."""
    global _model, _cat_enc, _brand_enc, _price_lookup, _df

    paths = cfg["paths"]

    if _model is None:
        model_path = paths["price_model"]
        if os.path.exists(model_path):
            _model = joblib.load(model_path)
            _cat_enc = joblib.load(paths["encoder_category"])
            _brand_enc = joblib.load(paths["encoder_brand"])
            logger.info("Price model and encoders loaded.")
        else:
            logger.warning(f"Price model not found at {model_path}. Using CSV-only mode.")

    if _df is None and os.path.exists(paths["price_csv"]):
        _df = pd.read_csv(paths["price_csv"])
        _df["name_lower"] = _df["name"].str.lower().str.strip()
        # Build a quick name → price lookup
        _price_lookup = dict(zip(_df["name_lower"], _df["price_inr"]))
        logger.info(f"Loaded {len(_df)} items from price CSV.")


def lookup_by_name(item_name: str) -> dict | None:
    """
    Try an exact (case-insensitive) lookup in the CSV.
    Returns a row dict or None.
    """
    if _df is None:
        return None
    key = item_name.lower().strip()
    matches = _df[_df["name_lower"] == key]
    if not matches.empty:
        return matches.iloc[0].to_dict()
    return None


def fuzzy_lookup(item_name: str) -> dict | None:
    """
    Substring search: return best matching row if any CSV name
    contains `item_name` (or vice versa).
    """
    if _df is None:
        return None
    key = item_name.lower().strip()
    mask = _df["name_lower"].str.contains(key, na=False, regex=False)
    if not mask.any():
        # Try the other direction
        for _, row in _df.iterrows():
            if row["name_lower"] in key:
                return row.to_dict()
        return None
    return _df[mask].iloc[0].to_dict()


def predict_price(
    item_name: str,
    category: str = "unknown",
    brand: str = "unknown",
    weight_g: float = 0.0,
    volume_ml: float = 0.0,
    is_organic: int = 0,
    shelf_life_days: int = 30,
    config_path: str = "config/config.yaml",
) -> dict:
    """
    Predict the price of a single item.

    Strategy (priority order):
      1. Exact name match in CSV  →  return CSV price
      2. Fuzzy name match         →  return CSV price
      3. ML model prediction      →  estimated price

    Returns a dict: {name, price, source, category, brand}
    """
    cfg = load_config(config_path)
    _load_artifacts(cfg)

    # 1. Exact lookup
    row = lookup_by_name(item_name)
    if row:
        return {
            "name": row["name"],
            "price": round_currency(float(row["price_inr"])),
            "source": "csv_exact",
            "category": row["category"],
            "brand": row["brand"],
        }

    # 2. Fuzzy lookup
    row = fuzzy_lookup(item_name)
    if row:
        return {
            "name": row["name"],
            "price": round_currency(float(row["price_inr"])),
            "source": "csv_fuzzy",
            "category": row["category"],
            "brand": row["brand"],
        }

    # 3. ML prediction (metadata must be provided)
    logger.info(f"Predicting price via ML for: {item_name}")
    feat = extract_features(
        category=category,
        brand=brand,
        weight_g=weight_g,
        volume_ml=volume_ml,
        is_organic=is_organic,
        shelf_life_days=shelf_life_days,
        category_encoder=_cat_enc,
        brand_encoder=_brand_enc,
    ).reshape(1, -1)

    raw_pred = float(_model.predict(feat)[0])
    # Apply a floor based on category heuristic
    floor = category_base_price(category) * 0.2
    price = round_currency(max(raw_pred, floor))

    return {
        "name": item_name,
        "price": price,
        "source": "ml_predicted",
        "category": category,
        "brand": brand,
    }


def predict_batch(items: list[dict], config_path: str = "config/config.yaml") -> list[dict]:
    """
    Predict prices for a list of item dicts.
    Each dict must have at least 'name'; other keys optional.
    """
    results = []
    for item in items:
        result = predict_price(
            item_name=item.get("name", "unknown"),
            category=item.get("category", "unknown"),
            brand=item.get("brand", "unknown"),
            weight_g=float(item.get("weight_g", 0) or 0),
            volume_ml=float(item.get("volume_ml", 0) or 0),
            is_organic=int(item.get("is_organic", 0) or 0),
            shelf_life_days=int(item.get("shelf_life_days", 30) or 30),
            config_path=config_path,
        )
        result["quantity"] = int(item.get("quantity", 1))
        result["total"] = round_currency(result["price"] * result["quantity"])
        results.append(result)
    return results


if __name__ == "__main__":
    # Quick smoke test
    test_items = [
        {"name": "Whole Milk 1L"},
        {"name": "Lays", "category": "snacks", "brand": "lays", "weight_g": 26},
        {"name": "Mystery Item", "category": "beverages", "brand": "generic",
         "volume_ml": 500, "shelf_life_days": 180},
    ]
    results = predict_batch(test_items)
    print("\n── Price Predictions ──────────────────────────────")
    for r in results:
        print(f"  {r['name']:<30} ₹{r['price']:>8.2f}  [{r['source']}]")