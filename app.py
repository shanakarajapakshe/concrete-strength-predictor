from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
from validation import split_by_mix
from local_strength import (
    LOCAL_DATA_PATH,
    OFFICE_DATA_PATH,
    fit_local_model,
    fit_office_model,
    local_features,
    office_features,
    recipe_groups,
)

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Concrete Strength Predictor",
    page_icon="🏗️",
    layout="wide"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .main { background-color: #0f1117; }
    .metric-box {
        background: #1a1d27;
        border: 1px solid #2a2d3a;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin: 6px 0;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #00d4aa; }
    .metric-label { font-size: 0.85rem; color: #aaa; margin-top: 4px; }
    .result-box {
        background: linear-gradient(135deg, #1a1d27, #0f1117);
        border: 2px solid #00d4aa;
        border-radius: 16px;
        padding: 30px;
        text-align: center;
        margin-top: 20px;
    }
    .result-mpa { font-size: 3rem; font-weight: 700; color: #00d4aa; }
    .result-grade { font-size: 1.2rem; color: #fff; margin-top: 8px; }
    .stButton > button {
        background: linear-gradient(135deg, #00d4aa, #0099ff);
        color: white;
        font-weight: 700;
        border: none;
        border-radius: 10px;
        padding: 12px 30px;
        font-size: 1rem;
        width: 100%;
        cursor: pointer;
    }
    .stButton > button:hover { opacity: 0.9; }
    h1 { color: #00d4aa !important; }
    h2, h3 { color: #ffffff !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# LOAD & TRAIN MODEL (cached)
# ─────────────────────────────────────────────
@st.cache_resource
def load_and_train():
    df = pd.read_csv(Path(__file__).with_name("concrete_data.csv"))
    X_train, X_test, y_train, y_test = split_by_mix(df)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # Community Cloud has tight process/resource limits. A single training worker
    # avoids joblib exhausting the container while keeping the same 200-tree model.
    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=1)
    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)
    r2   = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    return model, scaler, X_train.columns.tolist(), r2, rmse, len(y_train), y_test, y_pred, model.feature_importances_, df


@st.cache_resource
def load_local_model():
    baseline, scaler, columns, *_ = load_and_train()
    data = pd.read_csv(LOCAL_DATA_PATH)
    predictions = baseline.predict(scaler.transform(data[columns]))
    features = local_features(data, predictions)
    return fit_local_model(features, data["Strength"], recipe_groups(data, columns)), data


@st.cache_resource
def load_office_model():
    data = pd.read_csv(OFFICE_DATA_PATH)
    return fit_office_model(data), data


def get_grade(mpa):
    if mpa < 20:   return "M15 or below", "🟡 Low Strength",      "#f4c542"
    elif mpa < 30: return "M20–M25",       "🟢 Normal Strength",   "#4caf50"
    elif mpa < 40: return "M30–M35",       "🔵 Medium Strength",   "#4fc3f7"
    elif mpa < 60: return "M40–M55",       "🟣 High Strength",     "#ab47bc"
    else:          return "M60+",          "🔴 Very High Strength","#ef5350"


# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("# 🏗️ Concrete Compressive Strength Predictor")
st.markdown("Estimate compressive strength from your mix design.")
st.divider()

# Load model
with st.spinner("⚙️ Training model..."):
    model, scaler, feature_names, r2, rmse, train_count, y_test, y_pred, importances, df = load_and_train()

# ─────────────────────────────────────────────
# MODEL METRICS
# ─────────────────────────────────────────────
st.markdown("### 📊 Random Forest Performance on Held-Out Mix Recipes")
st.caption("Each mix recipe is held out as a group across curing ages. Scores are based on the bundled dataset.")
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f'<div class="metric-box"><div class="metric-value">{r2:.3f}</div><div class="metric-label">R² Score</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="metric-box"><div class="metric-value">{rmse:.2f}</div><div class="metric-label">RMSE (MPa)</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown(f'<div class="metric-box"><div class="metric-value">{train_count}</div><div class="metric-label">Training Samples</div></div>', unsafe_allow_html=True)
with c4:
    st.markdown(f'<div class="metric-box"><div class="metric-value">200</div><div class="metric-label">Decision Trees</div></div>', unsafe_allow_html=True)

st.divider()

# ─────────────────────────────────────────────
# PREDICT + CHARTS (two columns)
# ─────────────────────────────────────────────
left, right = st.columns([1, 1.6], gap="large")

with left:
    st.markdown("### 🧪 Enter Mix Proportions")
    method = st.selectbox(
        "Prediction model",
        ["CSEC site-cube model", "Sri Lanka mix-design model", "International reference model"],
    )
    is_site = method == "CSEC site-cube model"
    is_local = method == "Sri Lanka mix-design model"
    if is_site:
        office_model, office_data = load_office_model()
        st.caption(
            "Fitted to an office dataset provided by Civil and Structural Engineering "
            "Consultancy (CSEC): 194 Sri Lankan site batches representing 574 cube results. "
            "Held-out DTF MAE: 5.50 MPa."
        )
        design_grade = st.selectbox(
            "Design grade",
            sorted(office_data["Design grade"].unique().astype(int).tolist()),
            index=None,
            format_func=lambda grade: f"C{grade}",
        )
        silica_fume = st.number_input("Silica Fume (kg/m³)", min_value=0.0, step=1.0)
    elif is_local:
        local_model, local_data = load_local_model()
        st.caption("Fitted to 35 complete local mix designs with 7- and 28-day results.")
        design_grade = st.selectbox(
            "Design grade (from mix design)",
            sorted(local_data["Design grade"].unique().tolist()),
            index=None,
            format_func=lambda grade: f"C{grade}",
        )
        cement_type = st.selectbox("Cement type", local_data["Cement type"].unique().tolist())
        silica_fume = st.number_input("Silica Fume (kg/m³)", min_value=0.0, step=1.0)

    cement     = st.number_input("Cement (kg/m³)",            min_value=0.0, value=350.0, step=10.0)
    slag       = st.number_input("Blast Furnace Slag (kg/m³)", min_value=0.0, value=0.0,   step=10.0)
    fly_ash    = st.number_input("Fly Ash (kg/m³)",            min_value=0.0, value=0.0,   step=10.0)
    water      = st.number_input("Water (kg/m³)",              min_value=0.0, value=175.0, step=5.0)
    superp     = st.number_input("Superplasticizer (kg/m³)",   min_value=0.0, value=0.0,   step=1.0)
    coarse_agg = st.number_input("Coarse Aggregate (kg/m³)",   min_value=0.0, value=1050.0,step=10.0)
    fine_agg   = st.number_input("Fine Aggregate (kg/m³)",     min_value=0.0, value=800.0, step=10.0)
    if is_site:
        age = st.number_input("Actual test age (days)", min_value=7, max_value=56, value=28, step=1)
    elif is_local:
        age = st.selectbox("Age (days)", [7, 28], index=1)
    else:
        age = st.number_input("Age (days)", min_value=1, value=28, step=1)

    if st.button("🔍 Predict Strength"):
        input_df = pd.DataFrame([[cement, slag, fly_ash, water, superp, coarse_agg, fine_agg, age]],
                                 columns=feature_names)
        input_scaled = scaler.transform(input_df)
        prediction   = model.predict(input_scaled)[0]
        if is_site:
            if design_grade is None:
                st.error("Select the concrete design grade.")
            elif water == 0 or cement + slag + fly_ash + silica_fume == 0:
                st.error("Enter positive water and total binder quantities.")
            else:
                mix = input_df.assign(
                    **{"Design grade": design_grade, "Silica Fume": silica_fume}
                )
                prediction = office_model.predict(office_features(mix))[0]
                binder = cement + slag + fly_ash + silica_fume
                wc = water / binder
                grade_reference = office_data.loc[office_data["Design grade"].eq(design_grade)]
                warnings = []
                if not grade_reference["Cement"].min() <= cement <= grade_reference["Cement"].max():
                    warnings.append("cement")
                if not grade_reference["Water cement ratio"].min() <= wc <= grade_reference["Water cement ratio"].max():
                    warnings.append("water/cement ratio")
                if not grade_reference["Age"].min() <= age <= grade_reference["Age"].max():
                    warnings.append("age")
                if warnings:
                    st.warning(f"Outside the office C{design_grade} data range: {', '.join(warnings)}.")
                st.metric("Estimated site-cube strength", f"{prediction:.2f} MPa")
                st.caption("Experimental estimate. Confirm with the specified cube-testing procedure.")
        elif is_local:
            if design_grade is None:
                st.error("Select the grade specified in the mix design.")
            elif water == 0 or cement + slag + fly_ash + silica_fume == 0:
                st.error("Enter positive water and total binder quantities.")
            else:
                mix = input_df.assign(
                    **{"Design grade": design_grade, "Cement type": cement_type, "Silica Fume": silica_fume}
                )
                prediction = local_model.predict(local_features(mix, [prediction]))[0]
                ingredients = [column for column in feature_names if column != "Age"] + ["Silica Fume"]
                reference_mixes = local_data.loc[local_data["Design grade"].eq(design_grade), ingredients]
                quantities = mix[ingredients].iloc[0]
                outside = quantities.lt(reference_mixes.min()) | quantities.gt(reference_mixes.max())
                if outside.any():
                    st.warning(f"Outside the local C{design_grade} data range: {', '.join(outside.index[outside])}.")
                st.metric("Estimated compressive strength", f"{prediction:.2f} MPa")
        else:
            grade_code, grade_label, grade_color = get_grade(prediction)
            st.markdown(f"""
            <div class="result-box">
                <div class="result-mpa">{prediction:.2f} MPa</div>
                <div class="result-grade">{grade_label}</div>
                <div style="color:#aaa; margin-top:8px; font-size:0.9rem;">Concrete Grade: <b style="color:white">{grade_code}</b></div>
            </div>
            """, unsafe_allow_html=True)

with right:
    st.markdown("### 📈 Random Forest Visualizations")

    tab1, tab2, tab3 = st.tabs(["Actual vs Predicted", "Feature Importance", "Data Distribution"])

    with tab1:
        fig, ax = plt.subplots(figsize=(6, 4), facecolor="#1a1d27")
        ax.set_facecolor("#1a1d27")
        ax.scatter(np.array(y_test), y_pred, color="#4fc3f7", alpha=0.5, s=15, edgecolors="none")
        lims = [min(np.array(y_test).min(), y_pred.min())-2, max(np.array(y_test).max(), y_pred.max())+2]
        ax.plot(lims, lims, color="#00d4aa", linewidth=1.5, linestyle="--")
        ax.set_xlabel("Actual (MPa)", color="white", fontsize=9)
        ax.set_ylabel("Predicted (MPa)", color="white", fontsize=9)
        ax.tick_params(colors="white", labelsize=8)
        for spine in ax.spines.values(): spine.set_edgecolor("#2a2d3a")
        ax.grid(True, color="#2a2d3a", linestyle="--", linewidth=0.5, alpha=0.7)
        ax.text(0.05, 0.92, f"R² = {r2:.4f}", transform=ax.transAxes, color="#00d4aa", fontsize=9, fontweight="bold")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with tab2:
        fig2, ax2 = plt.subplots(figsize=(6, 4), facecolor="#1a1d27")
        ax2.set_facecolor("#1a1d27")
        sorted_idx = np.argsort(importances)
        colors = plt.cm.cool(np.linspace(0.2, 0.9, len(feature_names)))
        ax2.barh([feature_names[i] for i in sorted_idx], importances[sorted_idx],
                 color=colors, edgecolor="none", height=0.6)
        ax2.set_xlabel("Importance Score", color="white", fontsize=9)
        ax2.tick_params(colors="white", labelsize=8)
        for spine in ax2.spines.values(): spine.set_edgecolor("#2a2d3a")
        ax2.grid(True, color="#2a2d3a", linestyle="--", linewidth=0.5, alpha=0.7)
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    with tab3:
        fig3, ax3 = plt.subplots(figsize=(6, 4), facecolor="#1a1d27")
        ax3.set_facecolor("#1a1d27")
        ax3.hist(df["Strength"], bins=40, color="#4fc3f7", edgecolor="#0f1117", alpha=0.85)
        ax3.axvline(df["Strength"].mean(), color="#00d4aa", linewidth=1.5, linestyle="--", label=f"Mean: {df['Strength'].mean():.1f} MPa")
        ax3.set_xlabel("Compressive Strength (MPa)", color="white", fontsize=9)
        ax3.set_ylabel("Frequency", color="white", fontsize=9)
        ax3.tick_params(colors="white", labelsize=8)
        ax3.legend(fontsize=8, facecolor="#1a1d27", edgecolor="#2a2d3a", labelcolor="white")
        for spine in ax3.spines.values(): spine.set_edgecolor("#2a2d3a")
        ax3.grid(True, color="#2a2d3a", linestyle="--", linewidth=0.5, alpha=0.7)
        fig3.tight_layout()
        st.pyplot(fig3)
        plt.close(fig3)

st.divider()
st.markdown(
    "<center style='color:#777; font-size:0.85rem;'>"
    "Concrete Compressive Strength Predictor • Civil Engineering ML Project<br>"
    "Developed &amp; Owned by <strong>Shanaka Rajapakshe</strong> • &copy; 2026. All rights reserved."
    "</center>",
    unsafe_allow_html=True,
)
