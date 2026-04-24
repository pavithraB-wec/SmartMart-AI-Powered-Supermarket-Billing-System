"""
app/app.py
Flask application factory for the Smart Billing System.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from flask import Flask
from flask_cors import CORS
from src.utils.helpers import load_config, ensure_dirs


def create_app(config_path: str = "config/config.yaml") -> Flask:
    cfg = load_config(config_path)
    app_cfg = cfg["app"]
    paths = cfg["paths"]

    app = Flask(__name__, template_folder="templates", static_folder="static")

    # Core config
    app.config["MAX_CONTENT_LENGTH"] = app_cfg["max_content_length_mb"] * 1024 * 1024
    app.config["UPLOAD_FOLDER"] = paths["upload_folder"]
    app.config["BILLS_FOLDER"] = paths["bills_folder"]
    app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "smart-billing-dev-key")

    # Ensure required directories exist
    ensure_dirs(
        paths["upload_folder"],
        paths["bills_folder"],
        "models/yolo_model",
        "models/price_model",
    )

    # Extensions
    CORS(app)

    # Register blueprints
    from app.routes import bp
    app.register_blueprint(bp)

    return app