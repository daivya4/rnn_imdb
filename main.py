import streamlit as st
from pathlib import Path
from tensorflow.keras.datasets import imdb
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import sequence

MAX_LEN = 500
UNKNOWN_TOKEN_ID = 2
INDEX_OFFSET = 3
MODEL_PATH = Path(__file__).with_name("simple_rnn_imdb.h5")


@st.cache_resource
def load_artifacts():
    model = load_model(MODEL_PATH)
    word_index = imdb.get_word_index()
    return model, word_index


def preprocess_text(text, word_index):
    words = text.lower().split()
    encoded = [word_index.get(w, UNKNOWN_TOKEN_ID) + INDEX_OFFSET for w in words]
    return sequence.pad_sequences([encoded], maxlen=MAX_LEN)


def predict(text, model, word_index):
    x = preprocess_text(text, word_index)
    score = float(model.predict(x, verbose=0)[0][0])
    sentiment = "Positive" if score >= 0.5 else "Negative"
    return sentiment, score


def main():
    st.set_page_config(page_title="Sentiment Analyzer", page_icon="🎬")

    st.title("🎬 Movie Review Sentiment")
    st.caption("Simple RNN model trained on IMDB dataset")

    if not MODEL_PATH.exists():
        st.error("Model file not found")
        return

    model, word_index = load_artifacts()

    text = st.text_area(
        "Enter your review",
        height=180,
        placeholder="e.g. This movie was amazing with great acting..."
    )

    col1, col2 = st.columns([1, 1])

    with col1:
        if st.button("Analyze", use_container_width=True):
            if not text.strip():
                st.warning("Please enter a review")
                return

            sentiment, score = predict(text, model, word_index)

            st.subheader("Result")
            if sentiment == "Positive":
                st.success(f"{sentiment} 😊")
            else:
                st.error(f"{sentiment} 😐")

            st.metric("Score", f"{score:.4f}")

    with col2:
        st.subheader("Quick Try")
        if st.button("Positive example"):
            st.session_state["example"] = "This movie was absolutely amazing and I loved every part of it"
        if st.button("Negative example"):
            st.session_state["example"] = "This was boring, slow, and a complete waste of time"

        if "example" in st.session_state:
            st.info(st.session_state["example"])


if __name__ == "__main__":
    main()