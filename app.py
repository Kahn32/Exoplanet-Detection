import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="ExoScope",
    page_icon="🪐",
    layout="wide"
)



st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;900&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 20% 20%, rgba(90, 70, 180, 0.35), transparent 35%),
        radial-gradient(circle at 80% 10%, rgba(40, 180, 220, 0.20), transparent 30%),
        linear-gradient(135deg, #050816 0%, #090b22 45%, #02030a 100%);
    color: #f5f7ff;
}

.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    background-image:
        radial-gradient(#ffffff 0.7px, transparent 0.7px),
        radial-gradient(#9bdcff 0.6px, transparent 0.6px);
    background-size: 70px 70px, 120px 120px;
    background-position: 0 0, 40px 60px;
    opacity: 0.18;
    z-index: -1;
}

.hero {
    padding: 36px 38px;
    border-radius: 28px;
    background: rgba(255,255,255,0.075);
    border: 1px solid rgba(255,255,255,0.16);
    box-shadow: 0 0 50px rgba(100,180,255,0.12);
    backdrop-filter: blur(18px);
}

.hero-title {

    font-size: 58px;

    font-weight: 900;

    letter-spacing: -2px;

    color: #C8D3FF;

    text-shadow: 0 0 18px rgba(140,180,255,0.18);

}

.hero-subtitle {
    font-size: 18px;
    color: #cdd6ff;
    max-width: 900px;
    margin-top: 14px;
}

.glass-card {
    padding: 24px;
    border-radius: 24px;
    background: rgba(255,255,255,0.075);
    border: 1px solid rgba(255,255,255,0.14);
    box-shadow: 0 0 35px rgba(80, 140, 255, 0.10);
    backdrop-filter: blur(16px);
}

.section-title {
    font-size: 24px;
    font-weight: 800;
    margin-bottom: 8px;
}

.small-muted {
    color: #aeb8e8;
    font-size: 14px;
}

.status-confirmed {
    font-size: 38px;
    font-weight: 900;
    color: #62ff9d;
}

.status-false {
    font-size: 38px;
    font-weight: 900;
    color: #ff6b6b;
}

div[data-testid="stMetricValue"] {
    color: #ffffff;
    font-size: 30px;
}

div[data-testid="stMetricLabel"] {
    color: #bfc8ff;
}

.stDataFrame {
    border-radius: 18px;
    overflow: hidden;
}

button {
    border-radius: 12px !important;
}
</style>
""", unsafe_allow_html=True)



@st.cache_resource
def load_assets():
    model = joblib.load("xgb_exoplanet_model.pkl")
    preprocessor = joblib.load("preprocessor.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
    return model, preprocessor, feature_columns

model, preprocessor, feature_columns = load_assets()



def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()

    skewed_cols = [
        "koi_period",
        "koi_duration",
        "koi_depth",
        "koi_prad",
        "koi_insol",
        "koi_srad"
    ]

    for col in skewed_cols:
        if col in data.columns:
            data[f"log_{col}"] = np.log1p(data[col])

    original_cols = data.columns.tolist()

    for col in original_cols:
        data[f"{col}_missing"] = data[col].isna().astype(int)

    return data


def probability_gauge(probability: float):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability * 100,
        number={
            "suffix": "%",
            "font": {"size": 44, "color": "white"}
        },
        title={
            "text": "Confirmed Probability",
            "font": {"size": 18, "color": "#cdd6ff"}
        },
        gauge={
            "axis": {
                "range": [0, 100],
                "tickcolor": "#cdd6ff"
            },
            "bar": {"color": "#8be9fd"},
            "bgcolor": "rgba(255,255,255,0.05)",
            "borderwidth": 1,
            "bordercolor": "rgba(255,255,255,0.15)",
            "steps": [
                {"range": [0, 40], "color": "rgba(255, 90, 90, 0.28)"},
                {"range": [40, 70], "color": "rgba(255, 190, 90, 0.28)"},
                {"range": [70, 100], "color": "rgba(90, 255, 160, 0.28)"}
            ],
        }
    ))

    fig.update_layout(
        height=310,
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=55, b=10),
        font={"color": "white"}
    )

    return fig


def style_plot(fig, height=420):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.035)",
        font_color="white",
        margin=dict(l=25, r=25, t=50, b=35),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="white")
        )
    )
    return fig



st.markdown("""
<div class="hero">
    <div class="hero-title">ExoScope</div>
    <div class="hero-subtitle">
        An interactive mission-control dashboard for exploring Kepler Objects of Interest and identifying likely exoplanets using machine learning.
    </div>
</div>
""", unsafe_allow_html=True)

st.write("")



with st.sidebar:
    st.markdown("## Mission Control")
    st.caption("Upload a Kepler-style CSV file with raw KOI features.")

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    
if uploaded_file is None:
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="glass-card">
            <div class="section-title">Upload Raw KOI Data</div>
            <div class="small-muted">
                Use a CSV containing Kepler candidate measurements. The app handles feature engineering internally.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="glass-card">
            <div class="section-title">Run Exoplanet Inference</div>
            <div class="small-muted">
                The trained XGBoost model predicts whether each signal is likely a confirmed planet.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="glass-card">
            <div class="section-title">Explore Results</div>
            <div class="small-muted">
                Inspect probabilities, class distributions, confidence patterns, and individual candidates.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.stop()



data_raw = pd.read_csv(uploaded_file)
data = engineer_features(data_raw)

missing_features = [col for col in feature_columns if col not in data.columns]

if missing_features:
    st.error("The uploaded file is missing required raw Kepler columns.")
    st.write(missing_features)
    st.stop()

X = data[feature_columns]
X_processed = preprocessor.transform(X)

predictions = model.predict(X_processed)
probabilities = model.predict_proba(X_processed)[:, 1]

results = data_raw.copy()
results["Confirmed Probability"] = probabilities
results["Prediction"] = np.where(
    predictions == 1,
    "CONFIRMED",
    "FALSE POSITIVE"
)



total_objects = len(results)
confirmed_count = int((results["Prediction"] == "CONFIRMED").sum())
false_count = int((results["Prediction"] == "FALSE POSITIVE").sum())
avg_prob = results["Confirmed Probability"].mean()
high_confidence = int((results["Confirmed Probability"].between(0, 0.1) | results["Confirmed Probability"].between(0.9, 1)).sum())

m1, m2, m3, m4 = st.columns(4)

m1.metric("Objects Scanned", f"{total_objects:,}")
m2.metric("Predicted Confirmed", f"{confirmed_count:,}")
m3.metric("Predicted False Positive", f"{false_count:,}")
m4.metric("High-Confidence Calls", f"{high_confidence:,}")

st.write("")



left, right = st.columns([1, 1])

with left:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Prediction Distribution</div>', unsafe_allow_html=True)

    dist = results["Prediction"].value_counts().reset_index()
    dist.columns = ["Prediction", "Count"]

    fig = px.pie(
        dist,
        names="Prediction",
        values="Count",
        hole=0.62,
        color="Prediction",
        color_discrete_map={
            "CONFIRMED": "#62ff9d",
            "FALSE POSITIVE": "#ff6b6b"
        }
    )

    fig.update_traces(
        textposition="inside",
        textinfo="percent+label"
    )

    st.plotly_chart(style_plot(fig), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Probability Landscape</div>', unsafe_allow_html=True)

    fig = px.histogram(
        results,
        x="Confirmed Probability",
        nbins=35,
        color="Prediction",
        color_discrete_map={
            "CONFIRMED": "#62ff9d",
            "FALSE POSITIVE": "#ff6b6b"
        },
        opacity=0.88
    )

    fig.update_xaxes(range=[0, 1])
    fig.update_layout(
        xaxis_title="Confirmed Probability",
        yaxis_title="Object Count"
    )

    st.plotly_chart(style_plot(fig), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)



st.write("")
st.markdown('<div class="glass-card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">Candidate Explorer</div>', unsafe_allow_html=True)
st.markdown('<div class="small-muted">Select a candidate row to inspect its probability and raw measurements.</div>', unsafe_allow_html=True)

id_label_col = None
for possible_col in ["kepoi_name", "kepler_name", "kepid"]:
    if possible_col in results.columns:
        id_label_col = possible_col
        break

def row_label(idx):
    if id_label_col is not None:
        val = results.loc[idx, id_label_col]
        if pd.notna(val):
            return f"Row {idx} — {val}"
    return f"Row {idx}"

selected_index = st.selectbox(
    "Select candidate",
    options=list(results.index),
    format_func=row_label
)

selected_prob = float(results.loc[selected_index, "Confirmed Probability"])
selected_pred = results.loc[selected_index, "Prediction"]

c1, c2 = st.columns([1, 1.25])

with c1:
    st.plotly_chart(probability_gauge(selected_prob), use_container_width=True)

with c2:
    st.markdown("### Classification")

    if selected_pred == "CONFIRMED":
        st.markdown(
            f"<div class='status-confirmed'>{selected_pred}</div>",
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"<div class='status-false'>{selected_pred}</div>",
            unsafe_allow_html=True
        )

    st.write(f"Confirmed probability: **{selected_prob:.2%}**")

    core_cols = [
        "kepoi_name",
        "kepler_name",
        "koi_period",
        "koi_duration",
        "koi_depth",
        "koi_prad",
        "koi_teq",
        "koi_insol",
        "koi_impact",
        "koi_model_snr"
    ]

    visible_core_cols = [col for col in core_cols if col in data_raw.columns]

    if visible_core_cols:
        st.dataframe(
            data_raw.loc[[selected_index], visible_core_cols].T.rename(columns={selected_index: "Value"}),
            use_container_width=True
        )
    else:
        st.dataframe(
            data_raw.loc[[selected_index]].T.rename(columns={selected_index: "Value"}),
            use_container_width=True
        )

st.markdown('</div>', unsafe_allow_html=True)


if "koi_prad" in results.columns and "koi_period" in results.columns:
    st.write("")
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Candidate Map</div>', unsafe_allow_html=True)

    plot_df = results.copy()
    plot_df["Confirmed Probability (%)"] = plot_df["Confirmed Probability"] * 100

    fig = px.scatter(
        plot_df,
        x="koi_period",
        y="koi_prad",
        color="Prediction",
        size="Confirmed Probability (%)",
        hover_data=[col for col in ["kepoi_name", "kepler_name", "koi_depth", "koi_model_snr"] if col in plot_df.columns],
        color_discrete_map={
            "CONFIRMED": "#62ff9d",
            "FALSE POSITIVE": "#ff6b6b"
        },
        log_x=True,
        log_y=True
    )

    fig.update_layout(
        xaxis_title="Orbital Period (log scale)",
        yaxis_title="Planet Radius (log scale)"
    )

    st.plotly_chart(style_plot(fig, height=520), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)


st.write("")
st.markdown('<div class="glass-card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">Prediction Table</div>', unsafe_allow_html=True)

display_cols = ["Prediction", "Confirmed Probability"]

candidate_cols = [
    "kepoi_name",
    "kepler_name",
    "kepid",
    "koi_period",
    "koi_prad",
    "koi_depth",
    "koi_duration",
    "koi_model_snr"
]

for col in reversed(candidate_cols):
    if col in results.columns:
        display_cols.insert(0, col)

st.dataframe(
    results[display_cols],
    use_container_width=True,
    height=420
)

st.download_button(
    label="Download Predictions",
    data=results.to_csv(index=False),
    file_name="kepler_exoplanet_predictions.csv",
    mime="text/csv"
)

st.markdown('</div>', unsafe_allow_html=True)

