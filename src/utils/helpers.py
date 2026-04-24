"""
utils/helpers.py
Common utility functions for the Smart Billing System.
"""

import os
import yaml
import logging
import numpy as np
from datetime import datetime
from pathlib import Path

# ── Logging ──────────────────────────────────────────────────────────────────

def setup_logger(name: str, level=logging.INFO) -> logging.Logger:
    """Create a named logger with console + optional file handler."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(level)
        fmt = logging.Formatter(
            "[%(asctime)s] %(levelname)s [%(name)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        logger.addHandler(ch)
    return logger


# ── Config ────────────────────────────────────────────────────────────────────

def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load YAML config and return as dict."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ── File / Directory helpers ──────────────────────────────────────────────────

def ensure_dirs(*paths):
    """Create directories if they don't already exist."""
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def get_timestamp(fmt: str = "%Y%m%d_%H%M%S") -> str:
    return datetime.now().strftime(fmt)


def allowed_image(filename: str, extensions=None) -> bool:
    if extensions is None:
        extensions = {"jpg", "jpeg", "png", "webp", "bmp"}
    return "." in filename and filename.rsplit(".", 1)[1].lower() in extensions


# ── Numerical helpers ─────────────────────────────────────────────────────────

def round_currency(amount: float, decimals: int = 2) -> float:
    return round(float(amount), decimals)


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


# ── Detection / label helpers ─────────────────────────────────────────────────

def normalize_item_name(name: str) -> str:
    """Lowercase, strip, replace underscores/hyphens with spaces."""
    return name.lower().strip().replace("_", " ").replace("-", " ")


def parse_yolo_label(label_path: str) -> list:
    """
    Parse a YOLO annotation file.
    Returns list of dicts: {class_id, cx, cy, w, h}
    """
    annotations = []
    if not os.path.exists(label_path):
        return annotations
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                annotations.append(
                    {
                        "class_id": int(parts[0]),
                        "cx": float(parts[1]),
                        "cy": float(parts[2]),
                        "w": float(parts[3]),
                        "h": float(parts[4]),
                    }
                )
    return annotations


def bbox_area(w: float, h: float, img_w: int, img_h: int) -> float:
    """Pixel area of a normalised YOLO bounding box."""
    return (w * img_w) * (h * img_h)


# ── Invoice helpers ───────────────────────────────────────────────────────────

def generate_bill_id() -> str:
    """Generate a unique bill ID: SB-YYYYMMDD-HHMMSS."""
    return f"SB-{get_timestamp()}"


def format_inr(amount: float) -> str:
    """Format a float as Indian Rupee string."""
    return f"₹{amount:,.2f}"


# ── Feature engineering for price model ──────────────────────────────────────

CATEGORY_PRICE_MAP = {
    "dairy": 80,
    "grains": 200,
    "oils": 220,
    "vegetables": 40,
    "fruits": 80,
    "bakery": 50,
    "snacks": 70,
    "confectionery": 75,
    "beverages": 90,
    "personal_care": 175,
    "household": 175,
    "meat": 250,
    "eggs": 90,
    "frozen": 200,
    "condiments": 110,
    "pulses": 110,
    "staples": 40,
    "spices": 50,
    "noodles": 80,
    "cereals": 200,
    "canned": 80,
}


def category_base_price(category: str) -> float:
    return CATEGORY_PRICE_MAP.get(category.lower(), 100)


def extract_features(
    category: str,
    brand: str,
    weight_g: float,
    volume_ml: float,
    is_organic: int,
    shelf_life_days: int,
    category_encoder=None,
    brand_encoder=None,
) -> np.ndarray:
    """
    Build a feature vector for the price prediction model.
    Encoders are sklearn LabelEncoders (fitted during training).
    If None, integer hash encoding is used as fallback.
    """
    # Encode category
    if category_encoder:
        try:
            cat_enc = category_encoder.transform([category.lower()])[0]
        except ValueError:
            cat_enc = 0
    else:
        cat_enc = hash(category) % 50

    # Encode brand
    if brand_encoder:
        try:
            brand_enc = brand_encoder.transform([brand.lower()])[0]
        except ValueError:
            brand_enc = 0
    else:
        brand_enc = hash(brand) % 100

    # Derived features
    net_quantity = weight_g if weight_g > 0 else volume_ml
    quantity_per_rupee_proxy = net_quantity / max(1, category_base_price(category))

    features = np.array(
        [
            cat_enc,
            brand_enc,
            weight_g,
            volume_ml,
            is_organic,
            shelf_life_days,
            net_quantity,
            quantity_per_rupee_proxy,
            np.log1p(net_quantity),
            np.log1p(shelf_life_days),
        ],
        dtype=np.float32,
    )
    return features