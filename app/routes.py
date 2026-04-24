"""
app/routes.py
Flask API routes for the Smart Billing System.
"""

import os
import sys
import json
import uuid
from flask import (
    Blueprint, request, jsonify, send_file,
    current_app, render_template,
)
from werkzeug.utils import secure_filename

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.detection.detect import ItemDetector
from src.pricing.predict_price import predict_batch
from src.billing.generate_bill import build_bill, generate_pdf_bill, format_text_bill
from src.utils.helpers import setup_logger, allowed_image, ensure_dirs

logger = setup_logger("routes")

bp = Blueprint("main", __name__)

# Lazy-loaded detector (avoids loading YOLO at import time)
_detector: ItemDetector | None = None

def get_detector() -> ItemDetector:
    global _detector
    if _detector is None:
        _detector = ItemDetector(config_path="config/config.yaml")
    return _detector


# ── Pages ─────────────────────────────────────────────────────────────────────

@bp.route("/")
def index():
    return render_template("index.html")


# ── API: Health check ─────────────────────────────────────────────────────────

@bp.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "SmartBilling API"})


# ── API: Upload image → detect → price → bill ─────────────────────────────────

@bp.route("/api/scan", methods=["POST"])
def scan():
    """
    POST /api/scan
    Accepts a multipart image upload.
    Returns JSON with detected items, prices, and bill summary.
    """
    if "image" not in request.files:
        return jsonify({"error": "No image file provided. Use key 'image'."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    if not allowed_image(file.filename):
        return jsonify({"error": "Unsupported file type. Use JPG, PNG, WEBP."}), 415

    # Save upload
    upload_dir = current_app.config["UPLOAD_FOLDER"]
    ensure_dirs(upload_dir)
    fname = f"{uuid.uuid4().hex}_{secure_filename(file.filename)}"
    image_path = os.path.join(upload_dir, fname)
    file.save(image_path)
    logger.info(f"Image saved: {image_path}")

    try:
        # 1. Detect items
        detector = get_detector()
        detected = detector.detect(image_path)

        if not detected:
            return jsonify({
                "success": True,
                "items": [],
                "bill": None,
                "message": "No items detected in the image.",
            })

        # 2. Predict prices (only keep recognized items)
        priced_items = [p for p in predict_batch(detected, config_path="config/config.yaml") if p.get("source") != "unknown"]

        if not priced_items:
            return jsonify({
                "success": False,
                "items": [],
                "bill": None,
                "message": "No relevant recognized items found in upload.",
            }), 400

        # 3. Build bill
        bill = build_bill(priced_items, config_path="config/config.yaml")

        # 4. Generate PDF
        bills_dir = current_app.config["BILLS_FOLDER"]
        ensure_dirs(bills_dir)
        pdf_name = f"{bill['bill_id']}.pdf"
        pdf_path = os.path.join(bills_dir, pdf_name)

        pdf_url = None
        try:
            generate_pdf_bill(bill, pdf_path)
            pdf_url = f"/api/bill/download/{pdf_name}"
        except Exception as e:
            logger.warning(f"PDF generation skipped: {e}")

        return jsonify({
            "success": True,
            "items": priced_items,
            "bill": {
                **bill,
                "pdf_url": pdf_url,
                "text_bill": format_text_bill(bill),
            },
        })

    except Exception as e:
        logger.exception("Error during scan")
        return jsonify({"error": str(e)}), 500
    finally:
        # Clean up uploaded image
        if os.path.exists(image_path):
            os.remove(image_path)


# ── API: Download PDF bill ────────────────────────────────────────────────────

@bp.route("/api/bill/download/<filename>", methods=["GET"])
def download_bill(filename: str):
    bills_dir = current_app.config["BILLS_FOLDER"]
    path = os.path.join(bills_dir, secure_filename(filename))
    if not os.path.exists(path):
        return jsonify({"error": "Bill not found."}), 404
    return send_file(path, as_attachment=True, download_name=filename,
                     mimetype="application/pdf")


# ── API: Manual item entry ────────────────────────────────────────────────────

@bp.route("/api/bill/manual", methods=["POST"])
def manual_bill():
    """
    POST /api/bill/manual
    Body (JSON): { "items": [{"name": "...", "quantity": 1, ...}, ...] }
    Returns priced items + bill JSON.
    """
    data = request.get_json(silent=True)
    if not data or "items" not in data:
        return jsonify({"error": "Request body must be JSON with an 'items' list."}), 400

    items = data["items"]
    if not isinstance(items, list) or len(items) == 0:
        return jsonify({"error": "'items' must be a non-empty list."}), 400

    priced_items = [p for p in predict_batch(items, config_path="config/config.yaml") if p.get("source") != "unknown"]

    if not priced_items:
        return jsonify({"success": False, "items": [], "bill": None,
                        "message": "No relevant recognized items provided."}), 400

    bill = build_bill(priced_items, config_path="config/config.yaml")

    return jsonify({"success": True, "items": priced_items, "bill": bill})


# ── API: Train price model ────────────────────────────────────────────────────

@bp.route("/api/model/train", methods=["POST"])
def train_model():
    """Trigger price model re-training (long-running; use async in production)."""
    try:
        from src.pricing.train_model import train
        metrics = train(config_path="config/config.yaml")
        return jsonify({"success": True, "metrics": metrics})
    except Exception as e:
        logger.exception("Training failed")
        return jsonify({"error": str(e)}), 500