"""Streamlit GUI: run with `streamlit run app.py` from the project root.

Only loads models saved by the notebooks; nothing is trained here.
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from skimage import color, io

ROOT = Path(__file__).parent
sys.path += [str(ROOT / "part_b_images"), str(ROOT / "part_c_text")]

from preprocess import extract_features  # noqa: E402
from text_utils import clean_text  # noqa: E402

BIKE_MODEL_PATHS = {
    "KNN": ROOT / "models" / "knn_model.joblib",
    "Linear Regression": ROOT / "models" / "linear_regression_model.joblib",
}
BIKE_PREPROCESSOR_PATH = ROOT / "models" / "preprocessor.joblib"
TEXT_MODEL_PATHS = {
    "Logistic Regression": ROOT / "models" / "text_logreg.joblib",
    "Linear SVM": ROOT / "models" / "text_svm.joblib",
    "Voting Ensemble (LR + SVM)": ROOT / "models" / "text_voting.joblib",
}
FLOWER_MODELS_DIR = ROOT / "part_b_images" / "saved_models"


@st.cache_resource
def load_model(path):
    return joblib.load(path)


def warn_missing(path):
    st.warning(f"Model file not found: `{path.relative_to(ROOT)}`. Run the notebook that saves it first.")


# ---------- Part A: bike rentals (numerical) ----------

def read_bike_inputs():
    columns = st.columns(2)
    values = {
        "yr": columns[0].selectbox("Year", [0, 1], format_func=lambda v: ["2011", "2012"][v]),
        "mnth": columns[0].number_input("Month (1-12)", 1, 12, 6),
        "hr": columns[0].number_input("Hour (0-23)", 0, 23, 8),
        "weekday": columns[0].number_input("Weekday (0 = Sunday ... 6 = Saturday)", 0, 6, 1),
        "holiday": columns[0].selectbox("Holiday", [0, 1], format_func=lambda v: ["No", "Yes"][v]),
        "workingday": columns[1].selectbox("Working day", [1, 0], format_func=lambda v: ["No", "Yes"][v]),
        "weathersit": columns[1].selectbox(
            "Weather", [1, 2, 3, 4],
            format_func=lambda v: {1: "1 - Clear", 2: "2 - Mist", 3: "3 - Light rain/snow", 4: "4 - Heavy rain"}[v],
        ),
        "temp": columns[1].number_input("Temperature (normalized 0-1, = °C / 41)", 0.0, 1.0, 0.5),
        "hum": columns[1].number_input("Humidity (normalized 0-1, = % / 100)", 0.0, 1.0, 0.6),
        "windspeed": columns[1].number_input("Wind speed (normalized 0-1, = km/h / 67)", 0.0, 1.0, 0.2),
    }
    return pd.DataFrame([values])


def predict_bike_rentals(model, inputs):
    features = load_model(BIKE_PREPROCESSOR_PATH).transform(inputs)
    return model.predict(features)[0]


def show_bike_tab():
    st.header("Predict hourly bike rentals")
    model_path = BIKE_MODEL_PATHS[st.selectbox("Model", list(BIKE_MODEL_PATHS), key="bike_model")]
    for path in (model_path, BIKE_PREPROCESSOR_PATH):
        if not path.exists():
            return warn_missing(path)

    inputs = read_bike_inputs()
    if st.button("Predict rentals"):
        rentals = predict_bike_rentals(load_model(model_path), inputs)
        st.success(f"Predicted rentals: **{rentals:.0f}** bikes")


# ---------- Part B: flowers (images) ----------

def to_rgb(image):
    if image.ndim == 2:
        return color.gray2rgb(image)
    return image[..., :3]  # drops the alpha channel of PNGs


def scale_features(bundle, features):
    return (features - bundle["mean"]) / bundle["std"]


def predict_with_knn(bundle, features):
    return bundle["model"].predict([features])[0]


def predict_with_logreg(bundle, features):
    return np.argmax(features @ bundle["W"] + bundle["b"])


def predict_with_kmeans(bundle, features):
    return bundle["mapping"][bundle["model"].predict([features])[0]]


FLOWER_MODELS = {
    "Logistic Regression": ("logreg.joblib", predict_with_logreg),
    "KNN": ("knn.joblib", predict_with_knn),
    "K-Means": ("kmeans.joblib", predict_with_kmeans),
}


def predict_flower(model_name, image):
    file_name, predict = FLOWER_MODELS[model_name]
    bundle = load_model(FLOWER_MODELS_DIR / file_name)
    features = scale_features(bundle, extract_features(to_rgb(image)))
    return bundle["class_names"][predict(bundle, features)]


def show_flower_tab():
    st.header("Classify a flower image")
    model_name = st.selectbox("Model", list(FLOWER_MODELS))
    model_path = FLOWER_MODELS_DIR / FLOWER_MODELS[model_name][0]
    if not model_path.exists():
        return warn_missing(model_path)
    if "silhouette" in (bundle := load_model(model_path)):
        st.metric("Silhouette score (training clusters)", f"{bundle['silhouette']:.3f}")
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        return

    image = io.imread(uploaded)
    st.image(image, width=300)
    st.success(f"Prediction: **{predict_flower(model_name, image)}**")


# ---------- Part C: BBC news (text) ----------

def predict_category(bundle, text):
    vectorizer = bundle.get("tfidf") or bundle.get("vectorizer")
    features = vectorizer.transform([clean_text(text)])
    return bundle["model"].predict(features)[0]


def show_text_tab():
    st.header("Classify a news article")
    model_name = st.selectbox("Model", list(TEXT_MODEL_PATHS), key="text_model")
    model_path = TEXT_MODEL_PATHS[model_name]
    if not model_path.exists():
        return warn_missing(model_path)

    text = st.text_area("Paste the article text", height=200)
    if st.button("Predict category"):
        if not text.strip():
            st.warning("Please enter the article text first.")
        else:
            st.success(f"Category ({model_name}): **{predict_category(load_model(model_path), text)}**")


def main():
    st.title("ML Project – Model Predictions")
    bike_tab, flower_tab, text_tab = st.tabs(["Numerical", "Image", "Text"])
    with bike_tab:
        show_bike_tab()
    with flower_tab:
        show_flower_tab()
    with text_tab:
        show_text_tab()


main()