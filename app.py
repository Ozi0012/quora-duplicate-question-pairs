
import streamlit as st
import pandas as pd
import pickle

from scipy.sparse import hstack
from fuzzywuzzy import fuzz
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


# Load saved objects
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("count_vectorizer.pkl", "rb") as f:
    cv = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)


# Extract 17 numerical features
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
        "csc_min": common_stopwords / min_stop if min_stop else 0,
        "csc_max": common_stopwords / max_stop if max_stop else 0,
        "first_word_eq": int(q1_words[0] == q2_words[0]),
        "last_word_eq": int(q1_words[-1] == q2_words[-1]),
        "mean_len": (q1_num_words + q2_num_words) / 2,
        "min_len": min_len,
        "max_len": max_len,
        "len_ratio": min_len / max_len if max_len else 0,
        "abs_char_diff": abs(q1_length - q2_length),
        "abs_word_diff": abs(q1_num_words - q2_num_words),
        "common_words": common_words,
        "fuzz_ratio": fuzz.ratio(q1, q2),
        "fuzz_partial_ratio": fuzz.partial_ratio(q1, q2),
        "fuzz_token_sort_ratio": fuzz.token_sort_ratio(q1, q2),
        "fuzz_token_set_ratio": fuzz.token_set_ratio(q1, q2)
    }

    return pd.DataFrame([features])


# Prediction function
def predict_duplicate(q1, q2):

    features = extract_features(q1, q2)

    q1_bow = cv.transform([q1])
    q2_bow = cv.transform([q2])

    question_bow = hstack([q1_bow, q2_bow]).tocsr()

    features_scaled = scaler.transform(features)

    final_input = hstack([
        question_bow,
        features_scaled
    ]).tocsr()

    prediction = model.predict(final_input)[0]

    return prediction


# Streamlit interface
st.title("Quora Duplicate Question Pair Detection")

st.write(
    "Enter two questions below to check whether "
    "they have the same meaning."
)

q1 = st.text_area("Enter Question 1")
q2 = st.text_area("Enter Question 2")

if st.button("Predict"):

    if not q1.strip() or not q2.strip():
        st.warning("Please enter both questions.")

    else:
        prediction = predict_duplicate(q1.strip(), q2.strip())

        if prediction == 1:
            st.success("These questions are DUPLICATE.")
        else:
            st.info("These questions are NOT DUPLICATE.")
