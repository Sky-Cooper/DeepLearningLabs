import os
import numpy as np
from flask import Flask, render_template, request, url_for
from tf_keras.models import load_model
from PIL import Image, ImageOps

app = Flask(__name__)

# --- Configuration ---
UPLOAD_FOLDER = "static/uploads"
MODEL_PATH = "./model/pneumonia_classifier.h5"
LABELS_PATH = "./model/labels.txt"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Ensure upload directory exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- Load Model & Labels (Once at startup) ---
print("Loading model...")
try:
    model = load_model(MODEL_PATH)
    with open(LABELS_PATH, "r") as f:
        class_names = [a[:-1].split(" ")[1] for a in f.readlines()]
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    # We don't stop the app, but prediction will fail


# --- Helper Function: Preprocess Image ---
def prepare_image(image_path):
    """
    Matches the logic usually found in Teachable Machine 'util.py'
    1. Resize to 224x224
    2. Normalize to [-1, 1] or [0, 1] depending on model
    """
    data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
    image = Image.open(image_path).convert("RGB")

    # Resize and crop the image to 224x224
    size = (224, 224)
    image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)

    # Turn into numpy array
    image_array = np.asarray(image)

    # Normalize the image (standard for Teachable Machine models)
    normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1

    data[0] = normalized_image_array
    return data


# --- Routes ---
@app.route("/", methods=["GET", "POST"])
def index():
    prediction_text = None
    score_text = None
    uploaded_image_url = None

    if request.method == "POST":
        # Check if the post request has the file part
        if "file" not in request.files:
            return render_template("index.html", error="No file part")

        file = request.files["file"]

        if file.filename == "":
            return render_template("index.html", error="No selected file")

        if file:
            # Save the file
            filename = file.filename
            file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(file_path)

            # Generate URL for display
            uploaded_image_url = url_for("static", filename=f"uploads/{filename}")

            # Make Prediction
            try:
                data = prepare_image(file_path)
                prediction = model.predict(data)
                index = np.argmax(prediction)
                class_name = class_names[index]
                confidence_score = prediction[0][index]

                prediction_text = class_name
                score_text = f"{int(confidence_score * 1000) / 10}%"

            except Exception as e:
                return render_template("index.html", error=f"Prediction Error: {e}")

    return render_template(
        "index.html",
        prediction=prediction_text,
        score=score_text,
        image_url=uploaded_image_url,
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
