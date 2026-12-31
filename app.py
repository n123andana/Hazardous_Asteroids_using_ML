
from pathlib import Path

import streamlit as st
from sklearn.model_selection import StratifiedGroupKFold

from neo_hazard_classifier import FEATURES, SEED, load, predict_neo

st.set_page_config(page_title="NEO Hazard Classifier", page_icon="☄️")
st.title("☄️ Near-Earth Object Hazard Classifier")
st.write("Pick an example object, change any value, then press **Predict**.")

if not Path("neo_model.joblib").exists():
    st.error("Model not found. Run  python neo_hazard_classifier.py  first.")
    st.stop()


@st.cache_data
def examples():
    """One hazardous and one non-hazardous record from the test set."""
    df, y, groups = load("nasa.csv")
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    _, test = next(splitter.split(df, y, groups))
    X_test, y_test = df[FEATURES].iloc[test], y.iloc[test]
    return {
        "Non-hazardous example": X_test[y_test == 0].iloc[0].to_dict(),
        "Hazardous example": X_test[y_test == 1].iloc[0].to_dict(),
    }


choice = st.selectbox("Start from", list(examples()))
start = examples()[choice]

with st.form("inputs"):
    columns = st.columns(2)
    values = {}
    for i, name in enumerate(FEATURES):
        values[name] = columns[i % 2].number_input(
            name, value=float(start[name]), format="%.5f", key=f"{choice}-{name}")
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    label, probability = predict_neo(values)
    if label == "HAZARDOUS":
        st.error(f"**{label}**")
    else:
        st.success(f"**{label}**")
    st.metric("Model score for hazardous", f"{probability:.1%}")
    st.caption("A student project. 'Potentially hazardous' means worth monitoring, "
               "not that an impact is predicted.")