import pickle
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Mushroom Classifier", page_icon="🍄")

# Readable names for the UCI mushroom dataset codes (falls back to the raw code if missing)
LABELS = {
    "cap-shape": {"b": "bell", "c": "conical", "x": "convex", "f": "flat", "k": "knobbed", "s": "sunken"},
    "cap-surface": {"f": "fibrous", "g": "grooves", "y": "scaly", "s": "smooth"},
    "cap-color": {"n": "brown", "b": "buff", "c": "cinnamon", "g": "gray", "r": "green",
                  "p": "pink", "u": "purple", "e": "red", "w": "white", "y": "yellow"},
    "bruises": {"t": "bruises", "f": "no bruises"},
    "odor": {"a": "almond", "l": "anise", "c": "creosote", "y": "fishy", "f": "foul",
             "m": "musty", "n": "none", "p": "pungent", "s": "spicy"},
    "gill-attachment": {"a": "attached", "d": "descending", "f": "free", "n": "notched"},
    "gill-spacing": {"c": "close", "w": "crowded", "d": "distant"},
    "gill-size": {"b": "broad", "n": "narrow"},
    "gill-color": {"k": "black", "n": "brown", "b": "buff", "h": "chocolate", "g": "gray",
                   "r": "green", "o": "orange", "p": "pink", "u": "purple", "e": "red",
                   "w": "white", "y": "yellow"},
    "stalk-shape": {"e": "enlarging", "t": "tapering"},
    "stalk-root": {"b": "bulbous", "c": "club", "u": "cup", "e": "equal", "z": "rhizomorphs",
                   "r": "rooted", "?": "missing / unknown"},
    "stalk-surface-above-ring": {"f": "fibrous", "y": "scaly", "k": "silky", "s": "smooth"},
    "stalk-surface-below-ring": {"f": "fibrous", "y": "scaly", "k": "silky", "s": "smooth"},
    "stalk-color-above-ring": {"n": "brown", "b": "buff", "c": "cinnamon", "g": "gray",
                               "o": "orange", "p": "pink", "e": "red", "w": "white", "y": "yellow"},
    "stalk-color-below-ring": {"n": "brown", "b": "buff", "c": "cinnamon", "g": "gray",
                               "o": "orange", "p": "pink", "e": "red", "w": "white", "y": "yellow"},
    "veil-type": {"p": "partial", "u": "universal"},
    "veil-color": {"n": "brown", "o": "orange", "w": "white", "y": "yellow"},
    "ring-number": {"n": "none", "o": "one", "t": "two"},
    "ring-type": {"c": "cobwebby", "e": "evanescent", "f": "flaring", "l": "large",
                  "n": "none", "p": "pendant", "s": "sheathing", "z": "zone"},
    "spore-print-color": {"k": "black", "n": "brown", "b": "buff", "h": "chocolate",
                          "r": "green", "o": "orange", "u": "purple", "w": "white", "y": "yellow"},
    "population": {"a": "abundant", "c": "clustered", "n": "numerous", "s": "scattered",
                   "v": "several", "y": "solitary"},
    "habitat": {"g": "grasses", "l": "leaves", "m": "meadows", "p": "paths",
                "u": "urban", "w": "waste", "d": "woods"},
}


@st.cache_resource
def load_artifacts():
    with open("mushroom_model.pkl", "rb") as f:
        return pickle.load(f)


art = load_artifacts()
models = {"Decision Tree": art["tree_model"], "Logistic Regression": art["log_model"]}
encoders, cols = art["encoders"], art["feature_columns"]

st.title("🍄 Mushroom Edibility Classifier")
st.warning(
    "Educational demo only. Never decide whether a wild mushroom is safe to eat "
    "based on this app. Misidentification can be fatal."
)

model_name = st.selectbox("Model", list(models.keys()))
st.caption(f"Test accuracy: {art['accuracy'][model_name]:.2%}")

st.subheader("Mushroom features")
inputs = {}
grid = st.columns(2)
for i, col in enumerate(cols):
    codes = list(encoders[col].classes_)
    names = LABELS.get(col, {})
    with grid[i % 2]:
        inputs[col] = st.selectbox(
            col.replace("-", " ").title(),
            codes,
            format_func=lambda c, names=names: names.get(c, c),
            key=col,
        )

if st.button("Classify"):
    row = pd.DataFrame([inputs])
    for col in cols:
        row[col] = encoders[col].transform(row[col])
    row = row[cols]

    model = models[model_name]
    pred = model.predict(row)[0]
    label = encoders["class"].inverse_transform([pred])[0]   # 'e' or 'p'

    poisonous_code = encoders["class"].transform(["p"])[0]
    p_poison = model.predict_proba(row)[0][list(model.classes_).index(poisonous_code)]

    if label == "p":
        st.error(f"Predicted: POISONOUS (probability {p_poison:.1%})")
    else:
        st.success(f"Predicted: EDIBLE (poisonous probability {p_poison:.1%})")
        st.caption("Even if predicted edible, do not eat wild mushrooms based on this result.")