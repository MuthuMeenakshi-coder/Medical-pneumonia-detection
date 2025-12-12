from flask import Flask, render_template, request
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import img_to_array
from PIL import Image
import numpy as np
import os
import zipfile
import glob
import shutil

app = Flask(__name__)

# ===================================================
# MODEL LOADING
# ===================================================
MODEL_PATH = 'pneumonia_detector_model.h5'
model = load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

# ===================================================
# UPLOAD FOLDER
# ===================================================
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ===================================================
# PREDICT FOLDER FUNCTION
# ===================================================
def predict_folder(folder_path):
    image_paths = glob.glob(os.path.join(folder_path, '**', '*.*'), recursive=True)
    supported_ext = ('.jpg', '.jpeg', '.png', '.webp')
    image_paths = [p for p in image_paths if p.lower().endswith(supported_ext)]
    results = []

    if not image_paths:
        return []

    for img_path in image_paths:
        try:
            img = Image.open(img_path).convert('RGB')
            img = img.resize((150, 150))
            img_array = img_to_array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            pred = model.predict(img_array, verbose=0)
            prob = float(pred[0][0])

            if prob > 0.5:
                label = "PNEUMONIA"
                confidence = prob * 100
            else:
                label = "NORMAL"
                confidence = (1 - prob) * 100

            results.append({
                'filename': os.path.basename(img_path),
                'label': label,
                'confidence': round(confidence, 2),
                'path': img_path.replace('\\', '/')
            })
        except Exception as e:
            results.append({
                'filename': os.path.basename(img_path),
                'label': f"Error: {str(e)}",
                'confidence': 0,
                'path': ''
            })

    return results

# ===================================================
# ROUTES
# ===================================================
@app.route('/')
def home():
    return render_template('index.html', results=None)

@app.route('/predict', methods=['POST'])
def predict():
    if 'zipfile' not in request.files:
        return render_template('index.html', error="No ZIP file uploaded!")

    zip_file = request.files['zipfile']
    if zip_file.filename == '':
        return render_template('index.html', error="No file selected!")

    # Clean previous uploads
    folder_path = os.path.join(UPLOAD_FOLDER, 'current_folder')
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)
    os.makedirs(folder_path, exist_ok=True)

    # Save ZIP and extract
    zip_path = os.path.join(UPLOAD_FOLDER, zip_file.filename)
    zip_file.save(zip_path)

    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(folder_path)

    os.remove(zip_path)

    # Predict
    results = predict_folder(folder_path)
    return render_template('index.html', results=results)

# ===================================================
# RUN
# ===================================================
if __name__ == '__main__':
    app.run(debug=True)
