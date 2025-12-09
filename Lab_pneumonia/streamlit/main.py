import streamlit as st

# CHANGE: Import from tf_keras (Legacy) instead of keras (New)
from tf_keras.models import load_model
from PIL import Image
import numpy as np

# Ensure util.py is in the same folder, or this will fail
from util import classify, set_background

# Make sure this background file actually exists, or comment it out
try:
    set_background("./bgs/bg5.png")
except:
    pass  # Ignore if background image is missing

# set title
st.title("Pneumonia classification")

# set header
st.header("Please upload a chest X-ray image")

# upload file
file = st.file_uploader("", type=["jpeg", "jpg", "png"])

# load classifier
# This now uses the tf_keras loader which understands the old format
model = load_model("./model/pneumonia_classifier.h5")

# load class names
with open("./model/labels.txt", "r") as f:
    class_names = [a[:-1].split(" ")[1] for a in f.readlines()]
    f.close()

# display image
if file is not None:
    image = Image.open(file).convert("RGB")
    st.image(image, use_column_width=True)

    # classify image
    class_name, conf_score = classify(image, model, class_names)

    # write classification
    st.write("## {}".format(class_name))
    st.write("### score: {}%".format(int(conf_score * 1000) / 10))
