import os
import shutil
import numpy as np
from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from tf_keras.models import load_model
from PIL import Image, ImageOps

app = FastAPI()

# --- Configuration ---
UPLOAD_FOLDER = "static/uploads"
MODEL_PATH = "./model/pneumonia_classifier.h5"
LABELS_PATH = "./model/labels.txt"

# Ensure upload directory exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- Mount Static Files (CSS, Images) ---
# This tells FastAPI where to look when HTML asks for "/static/..."
app.mount("/static", StaticFiles(directory="static"), name="static")

# --- Setup Templates (Jinja2) ---
templates = Jinja2Templates(directory="templates")

# --- Load Model (Global) ---
print("Loading model...")
try:
    model = load_model(MODEL_PATH)
    with open(LABELS_PATH, "r") as f:
        class_names = [a[:-1].split(" ")[1] for a in f.readlines()]
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    class_names = []


# --- Helper Function: Preprocess Image ---
def prepare_image(image_path):
    data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
    image = Image.open(image_path).convert("RGB")
    size = (224, 224)
    image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)
    image_array = np.asarray(image)
    normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1
    data[0] = normalized_image_array
    return data


# --- Routes ---


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    # Just render the page with no data initially
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/", response_class=HTMLResponse)
async def predict_image(request: Request, file: UploadFile = File(...)):
    if not model:
        return templates.TemplateResponse(
            "index.html", {"request": request, "error": "Model not loaded properly."}
        )

    # 1. Save the uploaded file
    file_location = f"{UPLOAD_FOLDER}/{file.filename}"
    with open(file_location, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # 2. Prepare the image URL for display
    # FastAPI usually runs on port 8000
    image_url = f"/static/uploads/{file.filename}"

    try:
        # 3. Predict
        data = prepare_image(file_location)
        prediction = model.predict(data)
        index = np.argmax(prediction)
        class_name = class_names[index]
        confidence_score = prediction[0][index]

        score_text = f"{int(confidence_score * 1000) / 10}%"

        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "prediction": class_name,
                "score": score_text,
                "image_url": image_url,
            },
        )

    except Exception as e:
        return templates.TemplateResponse(
            "index.html", {"request": request, "error": f"Prediction Error: {e}"}
        )
