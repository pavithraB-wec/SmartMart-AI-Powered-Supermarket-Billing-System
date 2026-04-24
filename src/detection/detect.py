"""
detection/detect.py
Detect supermarket items in an image using a trained YOLOv8 model.

If the trained model (best.pt) is not yet available, the module falls back to
a rule-based mock detector so the rest of the pipeline can be tested.
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from src.utils.helpers import setup_logger, load_config, normalize_item_name

logger = setup_logger("detect")

# ── Class map: YOLO class index → item metadata ────────────────────────────────
# Populate this from your own training classes; this is a starter set.
CLASS_MAP = {
    0:  {"name": "Whole Milk 1L",          "category": "dairy",       "brand": "Amul"},
    1:  {"name": "Toned Milk 500ml",        "category": "dairy",       "brand": "Mother Dairy"},
    2:  {"name": "Curd 400g",              "category": "dairy",       "brand": "Amul"},
    3:  {"name": "Paneer 200g",            "category": "dairy",       "brand": "Amul"},
    4:  {"name": "Butter 100g",            "category": "dairy",       "brand": "Amul"},
    5:  {"name": "Basmati Rice 1kg",       "category": "grains",      "brand": "India Gate"},
    6:  {"name": "Wheat Flour 5kg",        "category": "grains",      "brand": "Aashirvaad"},
    7:  {"name": "Refined Oil 1L",         "category": "oils",        "brand": "Fortune"},
    8:  {"name": "Tomatoes 500g",          "category": "vegetables",  "brand": "Local"},
    9:  {"name": "Onions 1kg",             "category": "vegetables",  "brand": "Local"},
    10: {"name": "Potatoes 1kg",           "category": "vegetables",  "brand": "Local"},
    11: {"name": "Bananas 6pcs",           "category": "fruits",      "brand": "Local"},
    12: {"name": "Apples 4pcs",            "category": "fruits",      "brand": "Himachal"},
    13: {"name": "Bread White 400g",       "category": "bakery",      "brand": "Britannia"},
    14: {"name": "Chips Lays 26g",         "category": "snacks",      "brand": "Lays"},
    15: {"name": "Chips Lays 73g",         "category": "snacks",      "brand": "Lays"},
    16: {"name": "Cola 2L",               "category": "beverages",   "brand": "Coca-Cola"},
    17: {"name": "Cola 500ml",            "category": "beverages",   "brand": "Pepsi"},
    18: {"name": "Juice Orange 1L",       "category": "beverages",   "brand": "Tropicana"},
    19: {"name": "Water 1L",              "category": "beverages",   "brand": "Bisleri"},
    20: {"name": "Shampoo 200ml",         "category": "personal_care","brand": "Dove"},
    21: {"name": "Soap 100g",             "category": "personal_care","brand": "Dettol"},
    22: {"name": "Toothpaste 150g",       "category": "personal_care","brand": "Colgate"},
    23: {"name": "Detergent 1kg",         "category": "household",   "brand": "Ariel"},
    24: {"name": "Eggs 12pcs",            "category": "eggs",        "brand": "Nandini"},
    25: {"name": "Dal Toor 1kg",          "category": "pulses",      "brand": "Tata Sampann"},
    26: {"name": "Noodles 5-pack 350g",   "category": "noodles",     "brand": "Maggi"},
    27: {"name": "Corn Flakes 500g",      "category": "cereals",     "brand": "Kellogg's"},
    28: {"name": "Tomato Sauce 500g",     "category": "condiments",  "brand": "Maggi"},
    29: {"name": "Sugar 1kg",             "category": "staples",     "brand": "Local"},
}


# ── YOLO detector ─────────────────────────────────────────────────────────────

class ItemDetector:
    def __init__(self, config_path: str = "config/config.yaml"):
        self.cfg = load_config(config_path)
        self.yolo_cfg = self.cfg["yolo"]
        self.paths = self.cfg["paths"]
        self.model = None
        self._load_model()

    def _load_model(self):
        weights = self.paths["yolo_weights"]
        if os.path.exists(weights):
            try:
                from ultralytics import YOLO
                self.model = YOLO(weights)
                logger.info(f"YOLOv8 model loaded from {weights}")
            except Exception as e:
                logger.warning(f"Could not load YOLO model: {e}. Using mock detector.")
        else:
            logger.warning(
                f"Weights not found at {weights}. "
                "Train the model first or use the mock detector for testing."
            )

    # ── Public API ─────────────────────────────────────────────────────────────

    def detect(self, image_path: str) -> list[dict]:
        """
        Run detection on an image file.
        Returns a list of detected item dicts.
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        if self.model is not None:
            return self._run_yolo(image_path)
        else:
            logger.info("No YOLO model available – using mock detector.")
            return self._mock_detect(image_path)

    def detect_from_array(self, img: np.ndarray) -> list[dict]:
        """Accept a BGR numpy array (from cv2.imread or camera frame)."""
        tmp = "/tmp/_sbs_frame.jpg"
        cv2.imwrite(tmp, img)
        return self.detect(tmp)

    # ── YOLO inference ─────────────────────────────────────────────────────────

    def _run_yolo(self, image_path: str) -> list[dict]:
        results = self.model.predict(
            source=image_path,
            conf=self.yolo_cfg["conf_threshold"],
            iou=self.yolo_cfg["iou_threshold"],
            imgsz=self.yolo_cfg["img_size"],
            device=self.yolo_cfg["device"],
            verbose=False,
        )

        detections = []
        seen: dict[str, int] = {}  # name → count (for quantity tracking)

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].tolist()

                meta = CLASS_MAP.get(cls_id, {
                    "name": f"Unknown Item {cls_id}",
                    "category": "unknown",
                    "brand": "unknown",
                })
                name = meta["name"]
                seen[name] = seen.get(name, 0) + 1

                detections.append({
                    **meta,
                    "confidence": round(conf, 3),
                    "bbox": [round(v, 1) for v in xyxy],
                    "class_id": cls_id,
                })

        # Deduplicate: return unique items with quantity
        deduplicated = []
        added = set()
        for d in detections:
            n = d["name"]
            if n not in added:
                d["quantity"] = seen[n]
                deduplicated.append(d)
                added.add(n)

        logger.info(f"Detected {len(deduplicated)} unique item(s) in {image_path}")
        return deduplicated

    # ── Mock detector (for testing without trained model) ──────────────────────

    def _mock_detect(self, image_path: str) -> list[dict]:
        """
        Return a deterministic set of items based on the image's byte hash.
        Useful for UI/pipeline testing without a real model.
        """
        import hashlib
        with open(image_path, "rb") as f:
            digest = int(hashlib.md5(f.read()).hexdigest(), 16)

        # Pick 3-7 random items reproducibly
        rng = np.random.default_rng(digest % (2**32))
        n_items = int(rng.integers(3, 8))
        ids = rng.choice(list(CLASS_MAP.keys()), size=min(n_items, len(CLASS_MAP)),
                         replace=False)

        detections = []
        for cls_id in ids:
            meta = CLASS_MAP[int(cls_id)]
            qty = int(rng.integers(1, 4))
            detections.append({
                **meta,
                "confidence": round(float(rng.uniform(0.55, 0.97)), 3),
                "bbox": [0, 0, 100, 100],
                "class_id": int(cls_id),
                "quantity": qty,
            })

        logger.info(f"[MOCK] Generated {len(detections)} item(s) for {image_path}")
        return detections


# ── Training helper ─────────────────────────────────────────────────────────────

def train_yolo(config_path: str = "config/config.yaml"):
    """
    Fine-tune YOLOv8 on the dataset defined in config.yaml.
    Requires labelled images in data/images/ and data/labels/.
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        logger.error("ultralytics not installed. Run: pip install ultralytics")
        return

    cfg = load_config(config_path)
    yolo_cfg = cfg["yolo"]

    # Write a temporary YOLO dataset YAML
    dataset_yaml = _write_dataset_yaml(cfg)

    model = YOLO(yolo_cfg["model_base"])
    logger.info(f"Starting YOLOv8 training for {yolo_cfg['epochs']} epochs…")
    model.train(
        data=dataset_yaml,
        epochs=yolo_cfg["epochs"],
        imgsz=yolo_cfg["img_size"],
        batch=yolo_cfg["batch"],
        device=yolo_cfg["device"],
        project="models/yolo_model",
        name="train",
        exist_ok=True,
    )
    # Copy best weights
    best = "models/yolo_model/train/weights/best.pt"
    dest = cfg["paths"]["yolo_weights"]
    if os.path.exists(best):
        import shutil
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy(best, dest)
        logger.info(f"Best weights saved → {dest}")


def _write_dataset_yaml(cfg: dict) -> str:
    import yaml as _yaml
    paths = cfg["paths"]
    dataset = {
        "path": os.path.abspath("data"),
        "train": "images/train",
        "val": "images/val",
        "nc": len(CLASS_MAP),
        "names": [CLASS_MAP[i]["name"] for i in range(len(CLASS_MAP))],
    }
    out = "data/dataset.yaml"
    with open(out, "w") as f:
        _yaml.dump(dataset, f)
    return out


if __name__ == "__main__":
    detector = ItemDetector()
    # Test with any image path
    test_img = sys.argv[1] if len(sys.argv) > 1 else "data/images/val/test.jpg"
    if not os.path.exists(test_img):
        print(f"No image at {test_img}. Place a test image there to run detection.")
    else:
        items = detector.detect(test_img)
        print(f"\nDetected {len(items)} item(s):")
        for item in items:
            print(f"  [{item['confidence']:.2f}] {item['name']} x{item['quantity']}")