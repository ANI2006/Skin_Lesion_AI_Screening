import os
import numpy as np
from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename
from PIL import Image
import io

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload
app.config['UPLOAD_FOLDER'] = 'static/uploads'

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'bmp'}

MODEL_PATH  = 'model/skin_classifier.tflite'
LABELS_PATH = 'model/labels.txt'

FULL_NAMES = {
    "akiec": "Actinic Keratosis",
    "bcc":   "Basal Cell Carcinoma",
    "bkl":   "Benign Keratosis",
    "df":    "Dermatofibroma",
    "mel":   "Melanoma",
    "nv":    "Melanocytic Nevus",
    "vasc":  "Vascular Lesion",
}

DESCRIPTIONS = {
    "akiec": "A rough, scaly patch caused by years of sun exposure. Can progress to squamous cell carcinoma.",
    "bcc":   "The most common form of skin cancer. Rarely spreads but can cause local tissue damage if untreated.",
    "bkl":   "A non-cancerous skin growth that can appear waxy or rough. Common in older adults.",
    "df":    "A benign fibrous nodule usually found on the legs. Firm to touch, typically harmless.",
    "mel":   "The most dangerous form of skin cancer. Develops from pigment-producing cells (melanocytes).",
    "nv":    "A common benign mole formed from melanocytes. Most are harmless; monitor with ABCDE rule.",
    "vasc":  "Lesions involving blood vessels, including hemangiomas and angiokeratomas. Usually benign.",
}

RISK_TIER = {
    "akiec": "HIGH",
    "bcc":   "HIGH",
    "mel":   "HIGH",
    "bkl":   "LOW",
    "df":    "LOW",
    "nv":    "LOW",
    "vasc":  "MEDIUM",
}

RISK_MESSAGE = {
    "HIGH":   "Dermatologist consultation recommended promptly.",
    "MEDIUM": "Consider scheduling a routine skin check.",
    "LOW":    "Likely benign — monitor for changes using the ABCDE rule.",
}

interpreter = None
LABELS = []

def load_model():
    global interpreter, LABELS
    if not os.path.exists(MODEL_PATH):
        print(f"[WARNING] Model not found at {MODEL_PATH}. Place skin_classifier.tflite in the model/ folder.")
        return False
    try:
        import tensorflow as tf
        with open(LABELS_PATH) as f:
            LABELS = [line.strip() for line in f if line.strip()]
        interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
        interpreter.allocate_tensors()
        print(f"[OK] Model loaded. Labels: {LABELS}")
        return True
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        return False

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def predict_image(image_path):
    if interpreter is None:
        return None, "Model not loaded"
    try:
        import tensorflow as tf
        img = tf.io.read_file(image_path)
        img = tf.io.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, [224, 224])
        img = tf.cast(img, tf.float32)
        img_batch = tf.expand_dims(img, axis=0).numpy()

        input_details  = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        interpreter.set_tensor(input_details[0]['index'], img_batch)
        interpreter.invoke()
        probs = interpreter.get_tensor(output_details[0]['index'])[0]

        order = np.argsort(probs)[::-1]
        results = []
        for i in order:
            code = LABELS[i]
            results.append({
                "code":        code,
                "name":        FULL_NAMES.get(code, code),
                "description": DESCRIPTIONS.get(code, ""),
                "risk":        RISK_TIER.get(code, "LOW"),
                "probability": round(float(probs[i]) * 100, 1),
            })
        return results, None
    except Exception as e:
        return None, str(e)

@app.route('/')
def index():
    model_ready = interpreter is not None
    return render_template('index.html', model_ready=model_ready)

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image file in request'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    if not allowed_file(file.filename):
        return jsonify({'error': 'File type not allowed. Use JPG, PNG, or WEBP.'}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    results, error = predict_image(filepath)
    if error:
        return jsonify({'error': error}), 500

    top = results[0]
    return jsonify({
        'predictions': results,
        'top': top,
        'risk_message': RISK_MESSAGE.get(top['risk'], ''),
        'image_url': f'/static/uploads/{filename}',
    })

@app.route('/status')
def status():
    return jsonify({'model_loaded': interpreter is not None, 'labels': LABELS})

if __name__ == '__main__':
    load_model()
    app.run(debug=True, host='0.0.0.0', port=5001)
