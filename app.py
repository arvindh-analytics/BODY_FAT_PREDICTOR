## dashboard building 
## dashboard building
import json

import joblib
import pandas as pd
import streamlit as st
st.set_page_config(page_title="Body Fat Predictor")


@st.cache_resource
def load_files():
    model = joblib.load("bodyfat_model.pkl")
    with open("min_max_value.json") as f:
        min_max = json.load(f)
    return model, min_max


model, min_max = load_files()
features = list(model.feature_names_in_)
units = {"Age": "years", "Weight": "lbs", "Height": "inches"}

st.title("Body Fat Predictor")
st.write("Enter your measurements and click Predict.")

values = {}
col1, col2 = st.columns(2)
for i, name in enumerate(features):
    low, high = min_max[name]
    box = col1 if i % 2 == 0 else col2
    values[name] = box.number_input(
        f"{name} ({units.get(name, 'cm')})",
        min_value=low,
        max_value=high,
        value=round((low + high) / 2, 1),
        step=1.0 if name == "Age" else 0.1,
        format="%.0f" if name == "Age" else "%.1f",
    )

if st.button("Predict"):
    # scale the inputs the same way as in the notebook
    scaled = {
        c: (values[c] - min_max[c][0]) / (min_max[c][1] - min_max[c][0])
        for c in features
    }
    pred = model.predict(pd.DataFrame([scaled], columns=features))[0]

    # turn the scaled prediction back into real body fat %
    low, high = min_max["BodyFat"]
    body_fat = max(0.0, pred * (high - low) + low)

    st.success(f"Estimated body fat: {body_fat:.1f}%")
    st.caption("This is an estimate, not medical advice.")