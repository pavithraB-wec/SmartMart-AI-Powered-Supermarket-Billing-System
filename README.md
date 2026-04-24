
# 🛒 SmartMart – AI-Powered Supermarket Billing System

An end-to-end system that detects supermarket items from a photo and generates an itemised bill with predicted prices.

---

## Architecture

```
Photo → YOLOv8 Object Detection → Item List
                                     ↓
                          Price Prediction (XGBoost / CSV lookup)
                                     ↓
                          Bill Generation (PDF + JSON)
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the price model

```bash
python run.py --train-price
```

This reads `data/supermarket_data.csv`, trains an XGBoost regressor, and saves the model to `models/price_model/`.

### 3. (Optional) Fine-tune YOLOv8

Place labelled images in `data/images/` and YOLO annotations in `data/labels/`, then:

```bash
python run.py --train-yolo
```

If no trained YOLO weights are present, the system falls back to a **mock detector** that picks random items – useful for testing the full pipeline without a real model.

### 4. Run a demo bill (no image needed)

```bash
python run.py --demo
```

### 5. Start the web server

```bash
python run.py
```

Open **http://localhost:5000** in your browser.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Web UI |
| `GET` | `/api/health` | Health check |
| `POST` | `/api/scan` | Upload image → detect → price → bill |
| `POST` | `/api/bill/manual` | Submit item list → price → bill |
| `GET` | `/api/bill/download/<id>.pdf` | Download PDF bill |
| `POST` | `/api/model/train` | Retrain price model |

### POST `/api/scan`

```
Content-Type: multipart/form-data
Field: image (JPG / PNG / WEBP)
```

**Response:**
```json
{
  "success": true,
  "items": [
    { "name": "Whole Milk 1L", "price": 68.0, "quantity": 2,
      "total": 136.0, "source": "csv_exact", "category": "dairy" }
  ],
  "bill": {
    "bill_id": "SB-20240403-143012",
    "subtotal": 136.0,
    "gst_amount": 24.48,
    "grand_total": 160.48,
    "pdf_url": "/api/bill/download/SB-20240403-143012.pdf"
  }
}
```

### POST `/api/bill/manual`

```json
{
  "items": [
    { "name": "Eggs 12pcs", "quantity": 2 },
    { "name": "Basmati Rice 1kg", "quantity": 1 }
  ]
}
```

---

## Price Prediction Strategy

Prices are resolved using a 3-tier fallback:

1. **Exact CSV match** – item name matches a row in `supermarket_data.csv`
2. **Fuzzy CSV match** – substring match in the dataset
3. **XGBoost ML prediction** – uses category, brand, weight, volume, organic flag, shelf life as features

---

## Adding Your Own Items

Edit `data/supermarket_data.csv` and add rows:

```csv
item_id,name,category,brand,weight_g,volume_ml,is_organic,shelf_life_days,price_inr
101,My New Product,snacks,MyBrand,150,0,0,180,85
```

Then retrain the price model: `python run.py --train-price`

---

## Training Your Own YOLO Model

1. Collect images of your supermarket items
2. Annotate with [Roboflow](https://roboflow.com) or [LabelImg](https://github.com/heartexlabs/labelImg)
3. Export in YOLO format to `data/images/` and `data/labels/`
4. Update `CLASS_MAP` in `src/detection/detect.py`
5. Run `python run.py --train-yolo`

---

## Project Structure

```
smart-billing-system/
├── config/config.yaml          # All settings
├── data/
│   ├── images/                 # Training images
│   ├── labels/                 # YOLO annotations
│   └── supermarket_data.csv    # Price database (100 items included)
├── models/
│   ├── yolo_model/best.pt      # YOLOv8 weights (after training)
│   └── price_model/            # Saved XGBoost + encoders
├── src/
│   ├── detection/detect.py     # YOLO inference + mock detector
│   ├── pricing/
│   │   ├── train_model.py      # Train price model
│   │   └── predict_price.py    # Price lookup + ML prediction
│   ├── billing/generate_bill.py# PDF + text bill generation
│   └── utils/helpers.py        # Shared utilities
├── app/
│   ├── app.py                  # Flask factory
│   ├── routes.py               # API endpoints
│   └── templates/index.html    # Web UI
├── run.py                      # Entry point
└── requirements.txt
```

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Object Detection | YOLOv8 (Ultralytics) |
| Price ML Model | XGBoost / Random Forest |
| Backend | Flask + Flask-CORS |
| PDF Generation | ReportLab |
| Frontend | Vanilla HTML/CSS/JS |
| Image Processing | OpenCV + Pillow |