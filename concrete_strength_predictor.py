# =============================================================
#   Concrete Compressive Strength Predictor
#   Civil Engineering ML Project
#   Model: Random Forest Regressor
# =============================================================

# Streamlit Community Cloud was originally configured with this CLI file as
# its entrypoint. When Streamlit executes it, render the web application and
# stop before reaching the interactive input() loop below. Direct CLI usage is
# preserved when this file is launched with Python.
try:
    from streamlit.runtime.scriptrunner import get_script_run_ctx
except ImportError:
    get_script_run_ctx = None

if get_script_run_ctx is not None and get_script_run_ctx() is not None:
    import runpy
    from pathlib import Path as _Path

    import streamlit as st

    # Execute on every Streamlit rerun. A normal import is cached after the
    # first render and would leave the page blank when a widget changes.
    runpy.run_path(str(_Path(__file__).with_name("app.py")), run_name="__streamlit_app__")

    st.stop()

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
from validation import split_by_mix


# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
def load_data(filepath="concrete_data.csv"):
    df = pd.read_csv(filepath)
    print("=" * 55)
    print("  CONCRETE COMPRESSIVE STRENGTH PREDICTOR")
    print("=" * 55)
    print(f"\n✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"\n📋 Column Names:\n   {list(df.columns)}")
    print(f"\n📊 Basic Statistics:")
    print(df.describe().round(2).to_string())
    print(f"\n🔍 Missing Values: {df.isnull().sum().sum()}")
    return df


# ─────────────────────────────────────────────
# 2. PREPROCESS & SPLIT
# ─────────────────────────────────────────────
def preprocess(df):
    X_train, X_test, y_train, y_test = split_by_mix(df)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    print("\n✅ Data split complete. Each mix recipe is kept together across ages.")
    print(f"   Training samples : {X_train.shape[0]}")
    print(f"   Testing  samples : {X_test.shape[0]}")

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, X_train.columns.tolist()


# ─────────────────────────────────────────────
# 3. TRAIN MODEL
# ─────────────────────────────────────────────
def train_model(X_train, y_train):
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    print("\n✅ Random Forest model trained successfully!")
    return model


# ─────────────────────────────────────────────
# 4. EVALUATE MODEL
# ─────────────────────────────────────────────
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)

    r2  = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)

    print("\n" + "=" * 55)
    print("  MODEL EVALUATION RESULTS")
    print("=" * 55)
    print(f"   R² Score  : {r2:.4f}")
    print(f"   MSE       : {mse:.4f}")
    print(f"   RMSE      : {rmse:.4f} MPa")
    print("=" * 55)

    return y_pred, r2, mse, rmse


# ─────────────────────────────────────────────
# 5. PREDICT NEW SAMPLE
# ─────────────────────────────────────────────
def predict_strength(model, scaler, feature_names):
    print("\n" + "=" * 55)
    print("  PREDICT NEW CONCRETE MIX")
    print("=" * 55)
    print("  Enter values for each component (kg/m³):\n")

    prompts = {
        "Cement"            : "  Cement              (kg/m³): ",
        "Blast Furnace Slag": "  Blast Furnace Slag  (kg/m³): ",
        "Fly Ash"           : "  Fly Ash             (kg/m³): ",
        "Water"             : "  Water               (kg/m³): ",
        "Superplasticizer"  : "  Superplasticizer    (kg/m³): ",
        "Coarse Aggregate"  : "  Coarse Aggregate    (kg/m³): ",
        "Fine Aggregate"    : "  Fine Aggregate      (kg/m³): ",
        "Age"               : "  Age                  (days): ",
    }

    values = []
    for col in feature_names:
        label = prompts.get(col, f"  {col}: ")
        while True:
            try:
                val = float(input(label))
                values.append(val)
                break
            except ValueError:
                print("  ⚠️  Please enter a valid number.")

    input_df = pd.DataFrame([values], columns=feature_names)
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]

    print("\n" + "─" * 55)
    print(f"  🏗️  Predicted Compressive Strength: {prediction:.2f} MPa")
    print("─" * 55)

    # Strength classification
    if prediction < 20:
        grade = "M15 or below — Low Strength"
    elif prediction < 30:
        grade = "M20–M25 — Normal Strength"
    elif prediction < 40:
        grade = "M30–M35 — Medium Strength"
    elif prediction < 60:
        grade = "M40–M55 — High Strength"
    else:
        grade = "M60+ — Very High Strength"

    print(f"  📌 Concrete Grade: {grade}")
    print("─" * 55)

    return prediction


# ─────────────────────────────────────────────
# 6. VISUALIZE RESULTS
# ─────────────────────────────────────────────
def visualize(model, y_test, y_pred, feature_names, r2, rmse):
    y_test_arr = np.array(y_test)

    fig = plt.figure(figsize=(16, 10), facecolor="#0f1117")
    fig.suptitle(
        "Concrete Compressive Strength — Random Forest Regressor",
        fontsize=15, fontweight="bold", color="white", y=0.98
    )

    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    ACCENT   = "#00d4aa"
    SCATTER  = "#4fc3f7"
    RESIDUAL = "#ff6b6b"
    GRID_COL = "#2a2d3a"

    def style_ax(ax, title):
        ax.set_facecolor("#1a1d27")
        ax.tick_params(colors="white", labelsize=8)
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        ax.set_title(title, color=ACCENT, fontsize=10, fontweight="bold", pad=8)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID_COL)
        ax.grid(True, color=GRID_COL, linestyle="--", linewidth=0.5, alpha=0.7)

    # ── Plot 1: Actual vs Predicted ──
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.scatter(y_test_arr, y_pred, color=SCATTER, alpha=0.55, s=18, edgecolors="none")
    lims = [min(y_test_arr.min(), y_pred.min()) - 2,
            max(y_test_arr.max(), y_pred.max()) + 2]
    ax1.plot(lims, lims, color=ACCENT, linewidth=1.5, linestyle="--", label="Perfect Fit")
    ax1.set_xlim(lims); ax1.set_ylim(lims)
    ax1.set_xlabel("Actual Strength (MPa)")
    ax1.set_ylabel("Predicted Strength (MPa)")
    ax1.legend(fontsize=8, facecolor="#1a1d27", edgecolor=GRID_COL, labelcolor="white")
    ax1.text(0.05, 0.92, f"R² = {r2:.4f}", transform=ax1.transAxes,
             color=ACCENT, fontsize=9, fontweight="bold")
    style_ax(ax1, "Actual vs Predicted")

    # ── Plot 2: Residuals ──
    ax2 = fig.add_subplot(gs[0, 1])
    residuals = y_test_arr - y_pred
    ax2.scatter(y_pred, residuals, color=RESIDUAL, alpha=0.5, s=18, edgecolors="none")
    ax2.axhline(0, color=ACCENT, linewidth=1.5, linestyle="--")
    ax2.set_xlabel("Predicted Strength (MPa)")
    ax2.set_ylabel("Residuals (MPa)")
    style_ax(ax2, "Residual Plot")

    # ── Plot 3: Residual Distribution ──
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.hist(residuals, bins=35, color=SCATTER, edgecolor="#0f1117", alpha=0.85)
    ax3.axvline(0, color=ACCENT, linewidth=1.5, linestyle="--")
    ax3.set_xlabel("Residual (MPa)")
    ax3.set_ylabel("Frequency")
    ax3.text(0.65, 0.90, f"RMSE = {rmse:.2f} MPa", transform=ax3.transAxes,
             color=ACCENT, fontsize=9, fontweight="bold")
    style_ax(ax3, "Residual Distribution")

    # ── Plot 4: Feature Importance ──
    ax4 = fig.add_subplot(gs[1, 1])
    importances = model.feature_importances_
    sorted_idx  = np.argsort(importances)
    colors = plt.cm.cool(np.linspace(0.2, 0.9, len(feature_names)))
    bars = ax4.barh(
        [feature_names[i] for i in sorted_idx],
        importances[sorted_idx],
        color=colors, edgecolor="none", height=0.6
    )
    ax4.set_xlabel("Importance Score")
    style_ax(ax4, "Feature Importance")

    plt.savefig("concrete_results.png", dpi=150, bbox_inches="tight",
                facecolor="#0f1117")
    print("\n✅ Chart saved as 'concrete_results.png'")
    plt.show()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":

    # 1. Load
    df = load_data("concrete_data.csv")

    # 2. Preprocess
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess(df)

    # 3. Train
    model = train_model(X_train, y_train)

    # 4. Evaluate
    y_pred, r2, mse, rmse = evaluate_model(model, X_test, y_test)

    # 5. Visualize
    visualize(model, y_test, y_pred, feature_names, r2, rmse)

    # 6. Predict new sample
    print("\n─────────────────────────────────────────────────────")
    again = input("  Would you like to predict a new mix? (yes/no): ").strip().lower()
    while again in ("yes", "y"):
        predict_strength(model, scaler, feature_names)
        again = input("\n  Predict another mix? (yes/no): ").strip().lower()

    print("\n  ✅ Session complete. Thank you!\n")
