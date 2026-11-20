
import pickle
from pathlib import Path

import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model

# ----------------------------------
# File paths
# ----------------------------------
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "customer_review.h5"
TOKENIZER_PATH = BASE_DIR / "customer_token.pkl"

# IMPORTANT:
# Change 200 if your model was trained using a different maxlen.
MAX_LEN = 200

# ----------------------------------
# Streamlit page configuration
# ----------------------------------
st.set_page_config(
    page_title="Movie Review Sentiment Analysis",
    page_icon="🎬",
    layout="centered"
)

st.title("🎬 Movie Review Sentiment Analysis")
st.write(
    "Enter a movie review below. Your trained "
    "Bidirectional LSTM model will predict its sentiment."
)

# ----------------------------------
# Load model
# ----------------------------------
@st.cache_resource
def load_sentiment_model(model_path):
    return load_model(model_path, compile=False)


@st.cache_resource
def load_review_tokenizer(tokenizer_path):
    with open(tokenizer_path, "rb") as file:
        return pickle.load(file)


if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()

if not TOKENIZER_PATH.exists():
    st.error(f"Tokenizer file not found: {TOKENIZER_PATH}")
    st.stop()

try:
    model = load_sentiment_model(str(MODEL_PATH))
    tokenizer = load_review_tokenizer(str(TOKENIZER_PATH))
    st.success("Model and tokenizer loaded successfully!")

except Exception as e:
    st.error(f"Error loading model or tokenizer: {e}")
    st.stop()

# ----------------------------------
# Review input
# ----------------------------------
st.subheader("Enter Your Movie Review")

review = st.text_area(
    "Movie review",
    placeholder="Example: The movie was amazing and the acting was excellent!",
    height=150
)

# ----------------------------------
# Predict sentiment
# ----------------------------------
if st.button("Analyze Sentiment", type="primary"):

    if not review.strip():
        st.warning("Please enter a movie review first.")

    else:
        try:
            # Convert text to sequences using the original tokenizer
            sequences = tokenizer.texts_to_sequences([review])

            # Pad sequence to match model training input length
            padded_review = tf.keras.utils.pad_sequences(
                sequences,
                maxlen=MAX_LEN,
                padding="post",
                truncating="post"
            )

            # Get model prediction
            prediction = model.predict(padded_review, verbose=0)

            # Binary classification using sigmoid
            if prediction.shape[-1] == 1:
                score = float(prediction[0][0])

                st.subheader("Prediction")

                if score >= 0.5:
                    st.success("😊 Positive Review")
                else:
                    st.error("😞 Negative Review")

                st.write(f"Model output score: {score:.4f}")

            # Binary classification using two-class softmax
            elif prediction.shape[-1] == 2:
                probabilities = prediction[0]
                predicted_class = int(probabilities.argmax())

                st.subheader("Prediction")

                if predicted_class == 1:
                    st.success("😊 Positive Review")
                else:
                    st.error("😞 Negative Review")

                st.write(
                    "Predicted class score: "
                    f"{float(probabilities[predicted_class]):.2%}"
                )

            else:
                st.error(
                    f"Unexpected model output shape: {prediction.shape}. "
                    "Check your model's output layer."
                )

        except Exception as e:
            st.error(f"Prediction error: {e}")

st.divider()
st.caption(
    "Built with Python, Streamlit, TensorFlow and Keras."
)
