import streamlit as st
import pandas as pd
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Topic Detector", page_icon="📰")

CATS = ["sci.space", "rec.sport.hockey", "comp.graphics", "rec.autos"]
REMOVE = ("headers", "footers", "quotes")
LABELS = {
    "sci.space": "Space",
    "rec.sport.hockey": "Hockey",
    "comp.graphics": "Computer graphics",
    "rec.autos": "Cars",
}


@st.cache_resource(show_spinner="Loading data and training the model (first time only)...")
def build():
    train = fetch_20newsgroups(subset="train", categories=CATS, remove=REMOVE)
    test = fetch_20newsgroups(subset="test", categories=CATS, remove=REMOVE)
    vec = TfidfVectorizer(stop_words="english", lowercase=True)
    X_train = vec.fit_transform(train.data)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, train.target)
    acc = accuracy_score(test.target, model.predict(vec.transform(test.data)))
    names = [LABELS[n] for n in train.target_names]
    return vec, model, names, acc, len(train.data), len(test.data)


vec, model, names, acc, n_train, n_test = build()

st.title("Topic Detector")
st.write("A small text mining app. It reads a sentence and guesses the topic.")

col1, col2, col3 = st.columns(3)
col1.metric("Test accuracy", str(round(acc * 100, 1)) + "%")
col2.metric("Training texts", n_train)
col3.metric("Test texts", n_test)

st.caption("Topics: " + ", ".join(names) + "  |  Method: TF-IDF + Logistic Regression")

examples = {
    "Space": "The rocket reached orbit around the moon.",
    "Hockey": "He scored a goal in the third period.",
    "Computer graphics": "This GPU renders 3D images and textures quickly.",
    "Cars": "The engine and the brakes need repair.",
}

choice = st.selectbox("Pick an example (or write your own below):", ["(my own text)"] + list(examples.keys()))
default_text = examples.get(choice, "")
text = st.text_area("Your text:", value=default_text, height=120)

if st.button("Predict topic", type="primary"):
    if not text.strip():
        st.warning("Please type some text first.")
    else:
        X = vec.transform([text])
        probs = model.predict_proba(X)[0]
        best = int(probs.argmax())

        st.success("Predicted topic: " + names[best] + "  (" + str(round(probs[best] * 100, 1)) + "%)")
        st.bar_chart(pd.DataFrame({"probability": probs}, index=names))

        # Words from the text that pushed the decision most
        terms = vec.get_feature_names_out()
        found = X.nonzero()[1]
        scored = sorted(
            ((terms[i], X[0, i] * model.coef_[best][i]) for i in found),
            key=lambda x: -x[1],
        )[:5]
        if scored:
            st.write("Most important words: " + ", ".join(w for w, _ in scored))
        else:
            st.info("No known words found in this text. Try a longer sentence on one of the topics.")

st.divider()
with st.expander("How it works"):
    st.write(
        "1. Text is cleaned (lowercase, stop words removed).\n"
        "2. TF-IDF turns each text into numbers.\n"
        "3. Logistic Regression learns which words belong to which topic.\n"
        "4. The app shows the probability for each topic.\n\n"
        "Limit: TF-IDF only sees words, not meaning. Next step: Sentence-BERT."
    )
