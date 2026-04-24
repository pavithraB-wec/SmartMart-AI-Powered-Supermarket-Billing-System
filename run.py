"""
run.py
Entry point for the Smart Billing System.

Usage:
    python run.py                    # Start the Flask server
    python run.py --train-price      # Train the price ML model
    python run.py --train-yolo       # Fine-tune YOLOv8
    python run.py --demo             # Run a demo scan on a sample image
"""

import sys
import os

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(__file__))

from src.utils.helpers import load_config, setup_logger

logger = setup_logger("run")


def main():
    args = set(sys.argv[1:])

    if "--train-price" in args:
        logger.info("Starting price model training…")
        from src.pricing.train_model import train
        results = train()
        print("\n── Training Complete ──────────────────────────────")
        print(f"  MAE  : ₹{results['mae']:.2f}")
        print(f"  RMSE : ₹{results['rmse']:.2f}")
        print(f"  R²   : {results['r2']:.4f}")

    elif "--train-yolo" in args:
        logger.info("Starting YOLOv8 fine-tuning…")
        from src.detection.detect import train_yolo
        train_yolo()

    elif "--demo" in args:
        _run_demo()

    else:
        _start_server()


def _start_server():
    from app.app import create_app
    cfg = load_config()
    app = create_app()
    logger.info(
        f"Starting SmartBilling server at "
        f"http://{cfg['app']['host']}:{cfg['app']['port']}"
    )
    app.run(
        host=cfg["app"]["host"],
        port=cfg["app"]["port"],
        debug=cfg["app"]["debug"],
    )


def _run_demo():
    """Create a demo bill without an image (uses mock detector)."""
    from src.pricing.predict_price import predict_batch
    from src.billing.generate_bill import build_bill, format_text_bill, generate_pdf_bill

    demo_items = [
        {"name": "Whole Milk 1L",        "quantity": 2},
        {"name": "Eggs 12pcs",           "quantity": 1},
        {"name": "Basmati Rice 1kg",     "quantity": 1},
        {"name": "Chips Lays 73g",       "quantity": 3},
        {"name": "Tomatoes 500g",        "quantity": 1},
        {"name": "Bread White 400g",     "quantity": 1},
        {"name": "Cola 500ml",           "quantity": 2},
        {"name": "Detergent 1kg",        "quantity": 1},
    ]

    print("\n[1/3] Predicting prices…")
    priced = predict_batch(demo_items)

    print("[2/3] Building bill…")
    bill = build_bill(priced)

    print("[3/3] Rendering bill…\n")
    print(format_text_bill(bill))

    try:
        pdf_path = f"app/static/bills/{bill['bill_id']}.pdf"
        generate_pdf_bill(bill, pdf_path)
        print(f"\nPDF saved: {pdf_path}")
    except Exception as e:
        print(f"(PDF skipped: {e})")


if __name__ == "__main__":
    main()