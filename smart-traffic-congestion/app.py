"""Streamlit dashboard. Run with: streamlit run app.py"""
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from utils.preprocessing import (FEATURES, LABELS, MODEL_PATH, ROADS, WEATHER,
                                 add_target, load_data)

NAVY, BLUE = "#0b1f44", "#1d4ed8"
SIGNAL = {"Low": "#15803d", "Moderate": "#b45309", "High": "#b91c1c"}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

st.set_page_config(page_title="Traffic Congestion Predictor", page_icon="🚦", layout="wide")
st.markdown(f"""<style>
[data-testid="stSidebar"] {{background:{NAVY};}}
[data-testid="stSidebar"] * {{color:#fff;}}
[data-testid="stMetric"] {{border:1px solid #d5e0f3;border-top:4px solid {BLUE};
  border-radius:8px;padding:14px;background:#f8faff;}}
h1,h2,h3 {{color:{NAVY};}}
</style>""", unsafe_allow_html=True)


@st.cache_data
def get_data():
    return add_target(load_data())


@st.cache_resource
def get_bundle(modified: float):  # the timestamp reloads the model after retraining
    return joblib.load(MODEL_PATH)


def home(df, bundle):
    st.title("🚦 Smart Traffic Congestion Prediction")
    st.write("A Random Forest uses current traffic, weather and time to forecast whether a road "
             "will have Low, Moderate or High congestion in the **next hour**.")
    a, b, c = st.columns(3)
    a.metric("Records used", f"{len(df):,}")
    b.metric("Test accuracy", f"{bundle['accuracy']:.1%}")
    c.metric("High-congestion share", f"{(df['congestion'] == 'High').mean():.1%}")
    st.subheader("Congestion overview by road type (%)")
    table = pd.crosstab(df["road_type"], df["congestion"], normalize="index")[LABELS] * 100
    st.bar_chart(table, color=[SIGNAL[k] for k in LABELS])


def predict(df, bundle):
    st.title("Traffic prediction")
    st.caption("Enter the conditions observed now. The result is for the next hour.")
    a, b = st.columns(2)
    hour = a.slider("Hour of the day", 0, 23, 17)
    day = b.selectbox("Day of the week", DAYS)
    road = a.selectbox("Road type", list(ROADS))
    weather = b.selectbox("Weather condition", WEATHER)
    temp = a.number_input("Temperature (°C)", -10.0, 55.0, 29.0)
    rain = b.number_input("Rainfall (mm/h)", 0.0, 100.0, 0.0)
    capacity, free_speed = ROADS[road]
    volume = a.number_input(f"Current traffic volume (vehicles/h, capacity {capacity})",
                            0, int(capacity * 1.3), int(capacity * 0.6), key=f"vol_{road}")
    speed = b.number_input("Current average speed (km/h)", 0.0, 130.0,
                           float(free_speed * 0.8), key=f"spd_{road}")

    if st.button("Predict Traffic Congestion", type="primary"):
        index = DAYS.index(day)
        row = pd.DataFrame([{
            "hour": hour, "day_of_week": index, "is_weekend": int(index >= 5),
            "temperature": temp, "rainfall_mm": rain, "traffic_volume": volume,
            "avg_speed": speed, "weather": weather, "road_type": road}])[FEATURES]
        pipe = bundle["pipeline"]
        result = pipe.predict(row)[0]
        probs = dict(zip(pipe.classes_, pipe.predict_proba(row)[0]))
        st.markdown(f"<div style='background:{SIGNAL[result]};color:#fff;padding:20px;"
                    f"border-radius:8px;font-size:1.8rem'>{result} Congestion</div>",
                    unsafe_allow_html=True)
        for label in LABELS:
            st.progress(float(probs.get(label, 0)), text=f"{label}: {probs.get(label, 0):.1%}")


def visuals(df, bundle):
    st.title("Data visualization")
    road = st.selectbox("Road type", ["All roads", *ROADS])
    view = df if road == "All roads" else df[df["road_type"] == road]
    a, b = st.columns(2)
    with a:
        st.subheader("Traffic volume distribution")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        sns.histplot(view["traffic_volume"], bins=40, color=BLUE, ax=ax)
        st.pyplot(fig)
        plt.close(fig)
        st.subheader("Average volume by hour")
        st.line_chart(view.groupby("hour")["traffic_volume"].mean())
        st.subheader("Weather impact: average speed (km/h)")
        st.bar_chart(view.groupby("weather")["avg_speed"].mean())
    with b:
        st.subheader("Congestion level distribution")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        sns.countplot(data=view, x="congestion", hue="congestion", order=LABELS,
                      palette=SIGNAL, legend=False, ax=ax)
        st.pyplot(fig)
        plt.close(fig)
        st.subheader("Weekday versus weekend")
        kind = view["is_weekend"].map({0: "Weekday", 1: "Weekend"})
        st.line_chart(view.groupby(["hour", kind])["traffic_volume"].mean().unstack())
        st.subheader("Daily share of High congestion (%)")
        high = view["congestion"].eq("High").groupby(view["date_time"].dt.date).mean() * 100
        st.line_chart(high)


def performance(df, bundle):
    st.title("Model performance")
    a, b, c = st.columns(3)
    a.metric("Accuracy", f"{bundle['accuracy']:.1%}")
    b.metric("Baseline (always most common class)", f"{bundle['baseline']:.1%}")
    c.metric("Macro F1-score", f"{bundle['report']['macro avg']['f1-score']:.2f}")
    st.caption(f"Trained on {bundle['train_rows']:,} earlier rows, tested on "
               f"{bundle['test_rows']:,} later rows. Data is synthetic.")
    st.subheader("Classification report")
    st.dataframe(pd.DataFrame({k: bundle["report"][k] for k in LABELS}).T.round(3))
    a, b = st.columns(2)
    with a:
        st.subheader("Confusion matrix")
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(bundle["matrix"], annot=True, fmt="d", cmap="Blues",
                    xticklabels=LABELS, yticklabels=LABELS, ax=ax)
        ax.set(xlabel="Predicted", ylabel="Actual")
        st.pyplot(fig)
        plt.close(fig)
    with b:
        st.subheader("Feature importance")
        st.bar_chart(pd.Series(bundle["importance"]).sort_values(), horizontal=True)


def about(df, bundle):
    st.title("About the project")
    st.markdown("""
**Objective:** forecast next-hour traffic congestion as Low, Moderate or High.

**Technologies:** Python, Streamlit, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Joblib.

**Algorithm:** Random Forest, which combines the votes of many decision trees, each trained on a
random sample of the data.

**Dataset:** ⚠️ **synthetic**, generated by this project for demonstration. It is not real
historical traffic data, so the accuracy does not describe performance on real roads.

**Labels:** next hour's volume ÷ road capacity. Low < 0.45, Moderate 0.45 to < 0.75, High ≥ 0.75.

**Future enhancements:** real sensor or API data, holidays and events, location coordinates,
comparison with gradient boosting, live forecasts.
""")


PAGES = {"🏠 Home": home, "🔮 Prediction": predict, "📊 Visualization": visuals,
         "🎯 Model performance": performance, "ℹ️ About": about}
choice = st.sidebar.radio("Navigation", list(PAGES))
st.sidebar.caption("Demo built on synthetic data")

try:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run: python train_model.py")
    data, model_bundle = get_data(), get_bundle(MODEL_PATH.stat().st_mtime)
except Exception as error:  # missing files or a model from another scikit-learn version
    st.error(f"Could not load the project files: {error}\n\nRun `python train_model.py`.")
    st.stop()

PAGES[choice](data, model_bundle)
