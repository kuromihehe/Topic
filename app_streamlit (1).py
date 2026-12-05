import math
import re
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Topic Detector", page_icon="📰")

# ---------- Data: labeled sentences (no download needed) ----------
DATA = {
    "Space": [
        "The rocket reached orbit around the moon.",
        "Astronauts repaired the space station during a long spacewalk.",
        "The telescope found a new planet near a distant star.",
        "NASA plans to send a crew to Mars next decade.",
        "The satellite was launched into orbit by a powerful rocket.",
        "A comet passed close to the sun and glowed brightly.",
        "Scientists study black holes and galaxies using telescopes.",
        "The lunar lander touched down on the surface of the moon.",
        "The probe sent photos of Jupiter and its moons back to Earth.",
        "The astronaut floated inside the spacecraft in zero gravity.",
        "Mission control tracked the shuttle as it entered orbit.",
        "A meteor shower lit up the night sky over the observatory.",
        "The rover collected rock samples on the surface of Mars.",
        "Engineers tested the engines of the new launch vehicle.",
        "The space agency announced a mission to study the sun.",
        "Stars and planets are studied by astronomers every night.",
        "The spacecraft carried food and water to the space station.",
        "Astronomers watched the eclipse of the sun through a telescope.",
        "The shuttle crew prepared for the launch of the satellite.",
        "Saturn has rings made of ice and rock that orbit the planet.",
        "The mission sent a probe to explore an asteroid near Earth.",
        "The universe has billions of galaxies, stars and planets.",
    ],
    "Sports": [
        "He scored a goal in the third period.",
        "The team won the championship after a thrilling final game.",
        "The striker kicked the ball past the goalkeeper.",
        "She broke the world record in the hundred meter race.",
        "The coach praised the players after the tournament win.",
        "Fans filled the stadium to watch the football match.",
        "The pitcher threw a fast ball and the batter missed.",
        "The tennis player served an ace to win the set.",
        "The hockey team scored twice in overtime to win the game.",
        "The basketball player made a three point shot at the buzzer.",
        "The runner crossed the finish line and won the marathon.",
        "The referee blew the whistle and the match ended in a draw.",
        "Our school team trains every day for the league season.",
        "The swimmer won a gold medal at the olympic games.",
        "The goalkeeper saved a penalty and the crowd cheered.",
        "The players practiced passing and shooting before the game.",
        "The team trained hard and the coach picked the best players.",
        "The goal in the last minute decided the final of the cup.",
        "The athlete ran faster than every other player on the track.",
        "Both teams played well but the home team won the game.",
        "The crowd cheered as the player scored a point for the team.",
        "She joined the school team to play volleyball and compete.",
    ],
    "Technology": [
        "This GPU renders 3D images and textures quickly.",
        "The new phone has a faster processor and a better camera.",
        "Developers released a software update that fixes the bug.",
        "The laptop runs the program smoothly with sixteen gigabytes of memory.",
        "The company launched a cloud service for storing data.",
        "Machine learning models can recognize faces in photos.",
        "The server crashed because the database ran out of storage.",
        "He wrote code in Python to build a small web application.",
        "The wireless router improves the internet speed at home.",
        "Hackers attacked the network and stole user passwords.",
        "The app uses artificial intelligence to translate text.",
        "A new chip makes computers faster and saves battery power.",
        "The website loads slowly because of large image files.",
        "Engineers designed a robot controlled by a small computer.",
        "The keyboard and the monitor are connected to the computer.",
        "Cybersecurity experts recommend strong passwords and updates.",
        "The programmer fixed the error in the software before the release.",
        "A faster computer and a bigger screen make work easier.",
        "The startup built an app that uses data and machine learning.",
        "The system sends data over the network to a cloud server.",
        "He installed new software and updated the operating system.",
        "The camera sensor and the processor in this device are very fast.",
    ],
    "Food": [
        "The chef cooked fresh pasta with tomato sauce and basil.",
        "I baked a chocolate cake with sugar and butter for dessert.",
        "The restaurant serves delicious sushi and grilled fish.",
        "She added salt and pepper to the soup and stirred it.",
        "Fresh fruit and vegetables are healthy for breakfast.",
        "We ordered pizza with cheese and mushrooms for dinner.",
        "The bakery sells warm bread and sweet pastries every morning.",
        "He fried rice with eggs, onions and soy sauce.",
        "The curry was spicy and full of flavor.",
        "Ramen noodles in hot broth are perfect on a cold day.",
        "The kitchen smelled of garlic and roasted chicken.",
        "She drinks green tea and eats a small bowl of rice.",
        "The cafe makes coffee and fresh sandwiches for lunch.",
        "Grandma cooked a big meal with beef, potatoes and carrots.",
        "Ice cream and cookies are my favorite snacks.",
        "The recipe needs flour, milk, eggs and a little vanilla.",
        "For lunch she ate a bowl of noodles with vegetables and egg.",
        "The cook prepared a tasty soup with chicken, garlic and herbs.",
        "We drank hot tea and ate sweet cookies after dinner.",
        "The market sells fresh fish, fruit, cheese and bread.",
        "He added sugar and milk to his coffee at breakfast.",
        "The sauce needs butter, onion and a pinch of salt.",
    ],
}

EXAMPLES = [
    "The rocket reached orbit around the moon.",
    "He scored a goal in the third period.",
    "This GPU renders 3D images quickly.",
    "The chef cooked fresh pasta with tomato sauce.",
    "The doctor prescribed medicine for the infection.",
    "The new engine has more power and better brakes.",
]

STOP = set(
    "the and for with was were are his her their this that from into over after "
    "before near under during about a an of in on at to is it its by as be or but "
    "not we i you he she they our my your has have had will can".split()
)


def tok(text):
    words = re.findall(r"[a-z]+", text.lower())
    return [w for w in words if len(w) > 2 and w not in STOP]


# ---------- Big dataset: 20 Newsgroups (thousands of real posts) ----------
BIG_CATS = {
    "sci.space": "Space",
    "rec.sport.hockey": "Hockey",
    "comp.graphics": "Computer graphics",
    "rec.autos": "Cars",
    "sci.med": "Medicine",
}


def load_data():
    """Return (train, test, source). train/test are lists of (label, words)."""
    try:
        from sklearn.datasets import fetch_20newsgroups

        remove = ("headers", "footers", "quotes")
        tr = fetch_20newsgroups(subset="train", categories=list(BIG_CATS), remove=remove)
        te = fetch_20newsgroups(subset="test", categories=list(BIG_CATS), remove=remove)
        names = [BIG_CATS[n] for n in tr.target_names]
        train = [(names[t], tok(d[:2000])) for d, t in zip(tr.data, tr.target)]
        test = [(names[t], tok(d[:2000])) for d, t in zip(te.data, te.target)]
        return train, test, "20 Newsgroups (real posts)"
    except Exception:
        # No internet or no scikit-learn: use the small built-in sentences
        train, test = [], []
        for c in DATA:
            for i, s in enumerate(DATA[c]):
                (test if i % 4 == 3 else train).append((c, tok(s)))
        return train, test, "Built-in sentences (small)"


# ---------- Model: TF-IDF weighted Naive Bayes ----------
@st.cache_resource(show_spinner="Loading data and training (first time only)...")
def build():
    train, test, source = load_data()
    train = [(c, w) for c, w in train if w]
    test = [(c, w) for c, w in test if w]
    classes = sorted({c for c, _ in train})

    # document frequency and IDF
    df = {}
    for _, words in train:
        for w in set(words):
            df[w] = df.get(w, 0) + 1
    idf = {w: math.log((len(train) + 1) / (n + 1)) + 1 for w, n in df.items()}
    vocab_size = len(idf)

    # TF-IDF weighted word sums per class
    wsum = {c: {} for c in classes}
    tot = {c: 0.0 for c in classes}
    prior = {c: 0 for c in classes}
    for c, words in train:
        prior[c] += 1
        for w in words:
            wsum[c][w] = wsum[c].get(w, 0.0) + idf[w]
            tot[c] += idf[w]

    def logp(c, w):
        return math.log((wsum[c].get(w, 0.0) + 1) / (tot[c] + vocab_size))

    def predict(text):
        words = [w for w in tok(text) if w in idf]
        raw = []
        for c in classes:
            score = math.log(prior[c] / len(train))
            score += sum(idf[w] * logp(c, w) for w in words)
            raw.append(score)
        m = max(raw)
        ex = [math.exp(r - m) for r in raw]
        z = sum(ex)
        return words, [e / z for e in ex]

    correct = 0
    for c, words in test:
        _, probs = predict(" ".join(words))
        if classes[probs.index(max(probs))] == c:
            correct += 1
    acc = correct / len(test)

    return classes, idf, logp, predict, acc, len(train), len(test), source


classes, idf, logp, predict, acc, n_train, n_test, source = build()

# ---------- User interface ----------
st.title("Topic Detector")
st.write("A text mining web app: TF-IDF + Naive Bayes.")

c1, c2, c3 = st.columns(3)
c1.metric("Test accuracy", str(round(acc * 100)) + "%")
c2.metric("Training texts", n_train)
c3.metric("Test texts", n_test)

st.caption("Data: " + source + "  |  Topics: " + ", ".join(classes))

choice = st.selectbox("Pick an example (or write your own below):", ["(my own text)"] + EXAMPLES)
default_text = "" if choice == "(my own text)" else choice
text = st.text_area("Your text:", value=default_text, height=120)

if st.button("Predict topic", type="primary"):
    if not text.strip():
        st.warning("Please type some text first.")
    else:
        words, probs = predict(text)
        if not words:
            st.info("No known words found. Try a longer sentence about one of the topics.")
        else:
            best = probs.index(max(probs))
            st.success("Predicted topic: " + classes[best] + " (" + str(round(probs[best] * 100, 1)) + "%)")
            st.bar_chart(pd.DataFrame({"probability": probs}, index=classes))

            def score(w):
                others = [logp(c, w) for i, c in enumerate(classes) if i != best]
                return idf[w] * (logp(classes[best], w) - sum(others) / len(others))

            top = sorted(set(words), key=score, reverse=True)[:5]
            st.write("Most important words: " + ", ".join(top))

with st.expander("How it works"):
    st.write(
        "1. Text is lowercased and stop words are removed.\n"
        "2. TF-IDF gives each word a weight.\n"
        "3. Naive Bayes learns which words belong to which topic.\n"
        "4. The app shows a probability for each topic and the key words.\n\n"
        "Limit: it only sees words, not meaning. Next step: Sentence-BERT."
    )
