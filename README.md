# DermaScreen — Skin Lesion Classifier Web App

A Flask-based web application for skin lesion classification using your trained TFLite model.

---

## Project Structure

```
skin_classifier_web/
├── app.py                  ← Flask backend
├── requirements.txt        ← Python dependencies
├── README.md
├── model/                  ← PUT YOUR MODEL FILES HERE
│   ├── skin_classifier.tflite
│   └── labels.txt
├── templates/
│   └── index.html          ← Full web interface
└── static/
    └── uploads/            ← Uploaded images (auto-created)
```

---

## Setup — Step by Step

### 1. Extract your model files

Unzip your `skin_project_artifacts.zip`. You should get:
- `skin_classifier.tflite`
- `labels.txt`

Copy both files into the `model/` folder inside this project.

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> If you have issues with TensorFlow, install the lite-only runtime instead:
> ```bash
> pip install tflite-runtime
> ```
> Then in `app.py`, change `import tensorflow as tf` to `import tflite_runtime.interpreter as tflite`
> and use `tflite.Interpreter(...)` instead of `tf.lite.Interpreter(...)`.

### 4. Run the server

```bash
python app.py
```

The server starts at: **http://localhost:5000**

---

## Usage

1. Open your browser at `http://localhost:5000`
2. Upload a skin lesion image (JPG, PNG, or WEBP)
3. Click **Analyse Image**
4. View ranked predictions with confidence bars and risk tier

---

## API Reference

### `POST /predict`

Upload an image and receive predictions.

**Request:** `multipart/form-data` with field `image`

**Response:**
```json
{
  "predictions": [
    {
      "code": "nv",
      "name": "Melanocytic Nevus",
      "description": "...",
      "risk": "LOW",
      "probability": 87.3
    },
    ...
  ],
  "top": { ... },
  "risk_message": "Likely benign — monitor for changes.",
  "image_url": "/static/uploads/filename.jpg"
}
```

### `GET /status`

Check if the model is loaded.

```json
{ "model_loaded": true, "labels": ["akiec","bcc","bkl","df","mel","nv","vasc"] }
```

---

## Deployment (Production)

For deployment beyond localhost, use Gunicorn:

```bash
pip install gunicorn
gunicorn -w 2 -b 0.0.0.0:5000 app:app
```

Or with a `.env`-based config. Do NOT use Flask's built-in server in production.

---

## Disclaimer

This tool is a **screening aid** built as an academic final project. It is NOT a medical device and should NOT be used for clinical diagnosis. Always consult a qualified dermatologist.
