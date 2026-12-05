from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from preprocessing import clean

MODELS = Path(__file__).resolve().parent / "models"

st.set_page_config(page_title="Review Sentiment", page_icon="🎬")


@st.cache_resource
def load_models():
    dic = joblib.load(MODELS / "word_vectors_final.joblib")
    clf = joblib.load(MODELS / "svm_final.joblib")
    return dic, clf


dic, clf = load_models()


def analyze(review):
    """Return None if no word is known, otherwise the prediction details."""
    words = clean(review).split()
    known = [w for w in words if w in dic]
    if not known:
        return None

    vecs = np.array([dic[w] for w in known])
    x = vecs.mean(axis=0)

    score = float(clf.decision_function([x])[0])      # > 0 means positive
    confidence = 1 / (1 + np.exp(-abs(score)))        # rough, not a real probability

    # For a linear model, score = sum(word contributions) + bias, so each
    # word's contribution is exact: (w . vector) / number of known words.
    contrib = {}
    for w, c in zip(known, vecs @ clf.coef_[0] / len(known)):
        contrib[w] = contrib.get(w, 0.0) + float(c)

    return {
        "label": "Positive" if score > 0 else "Negative",
        "score": score,
        "bias": float(clf.intercept_[0]),
        "confidence": confidence,
        "contrib": contrib,
        "n_words": len(words),
        "n_known": len(known),
    }


EXAMPLES = {
    "Positive example": "An absolutely wonderful film. The acting was superb and the story kept me hooked until the end.",
    "Negative example": "A boring and predictable movie. The plot was pointless and the acting was terrible.",
    "Negation (hard case)": "This movie is not good at all.",
}


def set_example(text):
    st.session_state["review"] = text


st.title("🎬 Movie review sentiment")
st.caption("Self-supervised word vectors (hidden word prediction) + SVM, trained on IMDB with only 1,000 labeled reviews.")

st.write("Try an example:")
cols = st.columns(len(EXAMPLES))
for col, (name, text) in zip(cols, EXAMPLES.items()):
    col.button(name, on_click=set_example, args=(text,), use_container_width=True)

review = st.text_area("Write a movie review in English:", key="review", height=150)

if st.button("Predict", type="primary"):
    if not review.strip():
        st.warning("Please write a review first.")
    else:
        result = analyze(review)
        if result is None:
            st.error("None of the words in this review are in the model's vocabulary, so it cannot predict. "
                     "Try a longer review in English.")
        else:
            if result["label"] == "Positive":
                st.success(f"😊 Positive  (confidence ≈ {result['confidence']:.0%})")
            else:
                st.error(f"😞 Negative  (confidence ≈ {result['confidence']:.0%})")
            st.caption("The confidence is derived from the SVM's distance to the decision boundary. "
                       "It is an approximation, not a true probability.")

            if result["n_known"] < 5:
                st.info("Very few known words were found, so the prediction may be unreliable.")
            st.write(f"Words used by the model: {result['n_known']} of {result['n_words']}")

            st.subheader("Which words influenced the decision?")
            contrib = pd.Series(result["contrib"])
            contrib["(bias)"] = result["bias"]
            contrib = contrib.sort_values()
            top = pd.concat([contrib.head(5), contrib.tail(5)]).drop_duplicates().sort_values()
            st.bar_chart(top)
            st.caption(f"Sum of word contributions = {sum(result['contrib'].values()):+.2f}, "
                       f"bias = {result['bias']:+.2f}, total score = {result['score']:+.2f} "
                       "(above 0 = Positive).")