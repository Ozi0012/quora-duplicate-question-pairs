import os
import zipfile
import tempfile
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import joblib
import requests
import torch

from scipy.sparse import hstack, csr_matrix
from fuzzywuzzy import fuzz
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# --------------------------------------------------
# STREAMLIT PAGE SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="Duplicate Question Pair Detection",
    page_icon="❓",
    layout="centered"
)

st.title("Duplicate Question Pair Detection")

st.write(
    "Enter two questions below to check whether "
    "they have the same meaning."
)


# --------------------------------------------------
# MODEL A: LOAD EXISTING MODEL
# --------------------------------------------------

@st.cache_resource
def load_model_A():

    with open("model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("count_vectorizer.pkl", "rb") as f:
        cv = pickle.load(f)

    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    return model, cv, scaler


# --------------------------------------------------
# DOWNLOAD MODEL B AND MODEL D ASSETS
# --------------------------------------------------

@st.cache_resource
def download_model_assets():

    release_url = (
        "https://github.com/Ozi0012/"
        "quora-duplicate-question-pairs/"
        "releases/download/v2.0-models/deployment.zip"
    )

    root_dir = Path(tempfile.gettempdir()) / "duplicate_question_assets"
    deployment_dir = root_dir / "deployment"

    model_B_file = deployment_dir / "model_B_assets.pkl"
    model_D_dir = deployment_dir / "model_D"

    # Download only if the required files are not already present.
    if not model_B_file.exists() or not (
        model_D_dir / "model.safetensors"
    ).exists():

        root_dir.mkdir(parents=True, exist_ok=True)

        response = requests.get(release_url, timeout=300)
        response.raise_for_status()

        zip_path = root_dir / "deployment.zip"

        with open(zip_path, "wb") as f:
            f.write(response.content)

        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(root_dir)

    if not model_B_file.exists():
        raise FileNotFoundError(
            "Model B assets were not found in deployment.zip."
        )

    if not (model_D_dir / "model.safetensors").exists():
        raise FileNotFoundError(
            "Model D files were not found in deployment.zip."
        )

    return deployment_dir


# --------------------------------------------------
# MODEL B: LOAD MODEL AND ASSETS
# --------------------------------------------------

@st.cache_resource
def load_model_B(deployment_dir):

    assets = joblib.load(
        deployment_dir / "model_B_assets.pkl"
    )

    model = assets["model"]
    vectorizer = assets["vectorizer"]
    scaler = assets["scaler"]
    feature_columns = assets["feature_columns"]

    return model, vectorizer, scaler, feature_columns


# --------------------------------------------------
# MODEL B: LOAD SEMANTIC MODEL
# --------------------------------------------------

@st.cache_resource
def load_semantic_model():

    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        device="cpu"
    )


# --------------------------------------------------
# MODEL D: LOAD FINE-TUNED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model_D(model_D_dir):

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_D_dir),
        local_files_only=True
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_D_dir),
        local_files_only=True
    )

    model.to("cpu")
    model.eval()

    return tokenizer, model


# --------------------------------------------------
# EXTRACT 17 NUMERICAL FEATURES
# --------------------------------------------------

def extract_features(q1, q2):

    q1_words = q1.lower().split()
    q2_words = q2.lower().split()

    q1_set = set(q1_words)
    q2_set = set(q2_words)

    common_words = len(q1_set.intersection(q2_set))

    q1_num_words = len(q1_words)
    q2_num_words = len(q2_words)

    q1_stop = q1_set.intersection(ENGLISH_STOP_WORDS)
    q2_stop = q2_set.intersection(ENGLISH_STOP_WORDS)

    common_stopwords = len(q1_stop.intersection(q2_stop))

    q1_length = len(q1)
    q2_length = len(q2)

    min_len = min(q1_num_words, q2_num_words)
    max_len = max(q1_num_words, q2_num_words)

    min_stop = min(len(q1_stop), len(q2_stop))
    max_stop = max(len(q1_stop), len(q2_stop))

    features = {
        "cwc_min": common_words / min_len if min_len else 0,
        "cwc_max": common_words / max_len if max_len else 0,

        "csc_min": (
            common_stopwords / min_stop if min_stop else 0
        ),

        "csc_max": (
            common_stopwords / max_stop if max_stop else 0
        ),

        "first_word_eq": int(
            q1_words[0] == q2_words[0]
        ) if q1_words and q2_words else 0,

        "last_word_eq": int(
            q1_words[-1] == q2_words[-1]
        ) if q1_words and q2_words else 0,

        "mean_len": (q1_num_words + q2_num_words) / 2,

        "min_len": min_len,
        "max_len": max_len,

        "len_ratio": (
            min_len / max_len if max_len else 0
        ),

        "abs_char_diff": abs(q1_length - q2_length),

        "abs_word_diff": abs(
            q1_num_words - q2_num_words
        ),

        "common_words": common_words,

        "fuzz_ratio": fuzz.ratio(q1, q2),

        "fuzz_partial_ratio": fuzz.partial_ratio(q1, q2),

        "fuzz_token_sort_ratio": fuzz.token_sort_ratio(q1, q2),

        "fuzz_token_set_ratio": fuzz.token_set_ratio(q1, q2)
    }

    return pd.DataFrame([features])


# --------------------------------------------------
# MODEL A: PREDICTION
# --------------------------------------------------

def predict_model_A(q1, q2, model, cv, scaler):

    features = extract_features(q1, q2)

    q1_bow = cv.transform([q1])
    q2_bow = cv.transform([q2])

    question_bow = hstack(
        [q1_bow, q2_bow]
    ).tocsr()

    features_scaled = scaler.transform(features)

    final_input = hstack([
        question_bow,
        features_scaled
    ]).tocsr()

    prediction = model.predict(final_input)[0]

    probability = None

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(final_input)[0][1]

    return prediction, probability


# --------------------------------------------------
# MODEL B: PREDICTION
# --------------------------------------------------

def predict_model_B(
    q1,
    q2,
    model,
    vectorizer,
    scaler,
    feature_columns,
    semantic_model
):

    # Extract the original 17 features.
    features = extract_features(q1, q2)

    # Calculate semantic similarity.
    embeddings = semantic_model.encode(
        [q1, q2],
        convert_to_numpy=True
    )

    semantic_similarity = np.dot(
        embeddings[0],
        embeddings[1]
    ) / (
        np.linalg.norm(embeddings[0])
        * np.linalg.norm(embeddings[1])
    )

    features["semantic_similarity"] = semantic_similarity

    # Ensure the exact training feature order.
    features = features[feature_columns]

    # Scale numerical features.
    features_scaled = scaler.transform(features)

    # Create Bag of Words features.
    q1_bow = vectorizer.transform([q1])
    q2_bow = vectorizer.transform([q2])

    question_bow = hstack(
        [q1_bow, q2_bow]
    ).tocsr()

    # Combine BoW and numerical features.
    final_input = hstack([
        question_bow,
        csr_matrix(features_scaled)
    ]).tocsr()

    prediction = model.predict(final_input)[0]

    probability = None

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(final_input)[0][1]

    return prediction, probability


# --------------------------------------------------
# MODEL D: PREDICTION
# --------------------------------------------------

def predict_model_D(q1, q2, tokenizer, model):

    inputs = tokenizer(
        q1,
        q2,
        padding="max_length",
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

        prediction = torch.argmax(
            probabilities,
            dim=1
        ).item()

        duplicate_probability = probabilities[0][1].item()

    return prediction, duplicate_probability


# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

try:

    with st.spinner("Loading models..."):

        # Existing Model A
        model_A, cv_A, scaler_A = load_model_A()

        # Download Model B and D assets
        deployment_dir = download_model_assets()

        # Model B
        model_B, cv_B, scaler_B, feature_columns_B = (
            load_model_B(deployment_dir)
        )

        semantic_model = load_semantic_model()

        # Model D
        model_D_dir = deployment_dir / "model_D"

        tokenizer_D, model_D = load_model_D(model_D_dir)

    st.success("Models loaded successfully.")

except Exception as e:

    st.error("Could not load the models.")

    st.exception(e)

    st.stop()


# --------------------------------------------------
# USER INPUT
# --------------------------------------------------

st.divider()

selected_model = st.selectbox(
    "Select a model",
    [
        "Model A - Traditional ML",
        "Model B - ML with Semantic Similarity",
        "Model D - Fine-tuned Transformer"
    ]
)

q1 = st.text_area(
    "Enter Question 1",
    placeholder="Example: How can I earn money online?"
)

q2 = st.text_area(
    "Enter Question 2",
    placeholder="Example: How can I make money from the internet?"
)


# --------------------------------------------------
# PREDICTION BUTTON
# --------------------------------------------------

if st.button("Predict", type="primary"):

    if not q1.strip() or not q2.strip():

        st.warning("Please enter both questions.")

    else:

        q1_clean = q1.strip()
        q2_clean = q2.strip()

        try:

            with st.spinner("Making prediction..."):

                if selected_model == "Model A - Traditional ML":

                    prediction, probability = predict_model_A(
                        q1_clean,
                        q2_clean,
                        model_A,
                        cv_A,
                        scaler_A
                    )

                elif selected_model == (
                    "Model B - ML with Semantic Similarity"
                ):

                    prediction, probability = predict_model_B(
                        q1_clean,
                        q2_clean,
                        model_B,
                        cv_B,
                        scaler_B,
                        feature_columns_B,
                        semantic_model
                    )

                else:

                    prediction, probability = predict_model_D(
                        q1_clean,
                        q2_clean,
                        tokenizer_D,
                        model_D
                    )

            st.divider()

            if prediction == 1:

                st.success(
                    "These questions are DUPLICATE."
                )

            else:

                st.info(
                    "These questions are NOT DUPLICATE."
                )

            if probability is not None:

                st.write(
                    f"Duplicate probability: {probability:.2%}"
                )

        except Exception as e:

            st.error("Prediction failed.")

            st.exception(e)
