import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="F1 Race Outcome & Telemetry Analytics", page_icon="🏎️", layout="wide")

@st.cache_resource
def load_bundle():
    return joblib.load("./models/f1_race_predictor_bundle.joblib")

@st.cache_data
def load_data():
    df = pd.read_csv("./datasets/final_f1_dav_dataset.csv")
    if "grid" in df.columns:
        df["grid"] = df["grid"].replace(0, 20)
    telem_path = "./datasets/f1_laps_and_telemetry_2024_2025.csv"
    telem = pd.read_csv(telem_path) if os.path.exists(telem_path) else None
    return df, telem

def diagnose_race_outcome(race_slice, top_pick, actual_winner, quali_col, telem_df=None):
    """Generates data-driven domain explanations when the model's Top-1 pick differs from the actual winner."""
    driver_col = "code" if "code" in race_slice.columns else "surname"
    pick_name = top_pick.get(driver_col, "Top Pick")
    win_name = actual_winner.get(driver_col, "Actual Winner")

    if pick_name == win_name:
        return True, [
            f"**Accurate Pre-Race Read:** {win_name} converted P{int(actual_winner['grid'])} start and strong qualifying pace into a race victory, matching the model's #1 pre-race ranking ({top_pick['Win Probability (%)']:.1f}%)."
        ]

    reasons = []
    winner_rank = int(race_slice[race_slice[driver_col] == win_name].index[0]) + 1
    prob_gap = top_pick["Win Probability (%)"] - actual_winner["Win Probability (%)"]

    # 1. Close Pre-Race Contender (Top-3 Hit / Razor-thin margin)
    if winner_rank <= 3:
        reasons.append(
            f"**Razor-Thin Front-Row Battle (Model Rank #{winner_rank}):** Actual winner **{win_name}** was already flagged as a top-{winner_rank} contender ({actual_winner['Win Probability (%)']:.1f}% vs. {pick_name}'s {top_pick['Win Probability (%)']:.1f}%, a margin of just {prob_gap:.1f}%)."
        )

    # 2. Pre-Race Favorite Suffered In-Race Incident / DNF / Drop-off
    pick_finish = int(top_pick["positionOrder"])
    pick_status = str(top_pick.get("status", ""))
    if pick_finish >= 15 or (pick_status and "Finished" not in pick_status and "+" not in pick_status):
        status_note = f" ({pick_status})" if pick_status else ""
        reasons.append(
            f"**Favorite Suffered In-Race Setback:** Pre-race favorite **{pick_name}** dropped from P{int(top_pick['grid'])} to **P{pick_finish}**{status_note}—an unobservable in-race incident (collision, mechanical DNF, or penalty)."
        )
    elif pick_finish > 3:
        reasons.append(
            f"**Pace / Strategy Regression:** Pre-race favorite **{pick_name}** slipped from P{int(top_pick['grid'])} at the start to finish **P{pick_finish}**."
        )

    # 3. Tyre Strategy Divergence
    if "starting_compound" in race_slice.columns:
        pick_comp = str(top_pick["starting_compound"]).upper()
        win_comp = str(actual_winner["starting_compound"]).upper()
        if pick_comp != win_comp and win_comp != "NAN":
            reasons.append(
                f"**Offset Tyre Strategy:** **{win_name}** started on **{win_comp}** tyres compared to **{pick_name}** on **{pick_comp}**, enabling an alternative pit-window / undercut/overcut strategy."
            )

    # 4. High-Overtaking Track Charge
    if int(actual_winner["grid"]) >= 3:
        overtake_idx = float(race_slice["circuit_overtake_index"].iloc[0])
        track_type = "high-overtaking" if overtake_idx >= 0.5 else "track-position"
        reasons.append(
            f"**Charge Through the Field (P{int(actual_winner['grid'])} → P1):** **{win_name}** overcame a {actual_winner[quali_col]:.0f} ms qualifying deficit on a {track_type} circuit (Overtake Index: {overtake_idx:.2f})."
        )

    # 5. Weather / Safety Car Chaos (from race flags or telemetry)
    is_wet = int(race_slice.get("is_wet_race", pd.Series([0])).iloc[0]) == 1
    if is_wet:
        reasons.append(
            "**Wet / Mixed-Weather Volatility:** Rainfall introduced high-variance tyre crossover decisions that disrupt dry-pace qualifying hierarchies."
        )

    if telem_df is not None and "race_name" in telem_df.columns and "is_neutralized_lap" in telem_df.columns:
        gp_name = str(race_slice["name"].iloc[0])
        season_yr = int(race_slice["year"].iloc[0])
        sub_t = telem_df[
            (telem_df["season"] == season_yr) &
            (telem_df["race_name"].str.lower().apply(lambda x: x in gp_name.lower() or gp_name.lower() in x))
        ]
        if not sub_t.empty:
            sc_laps = sub_t[sub_t["is_neutralized_lap"] == True]["lap_number"].nunique() if "lap_number" in sub_t.columns else 0
            if sc_laps >= 3:
                reasons.append(
                    f"**Safety Car / VSC Neutralization ({sc_laps} Laps):** Neutralized race laps compressed field gaps and created opportunistic cheap pit-stop windows."
                )

    if not reasons:
        reasons.append(
            f"**Race-Day Execution Shift:** **{win_name}** (started P{int(actual_winner['grid'])}) outperformed pre-race pace priors through superior race stint management."
        )

    return False, reasons

bundle = load_bundle()
df, telem = load_data()

rf_pipe = bundle["rf_pipeline"]
xgb_pipe = bundle["xgb_pipeline"]
num_features = bundle["num_features"]
cat_features = bundle["cat_features"]
quali_col = bundle["quali_col"]
feature_cols = num_features + cat_features

st.title("🏎️ Formula 1 Race Outcome Prediction & Strategy Simulator")
st.markdown(
    "Leak-free machine learning pipeline trained on **2018–2023** F1 seasons and evaluated on **2024–2025** "
    "using circuit-level OpenF1 thermal and tyre compound priors."
)

st.sidebar.header("⚙️ Model Configuration")
model_choice = st.sidebar.radio(
    "Active Inference Engine",
    ["Random Forest (Best Top-1 Accuracy: 50.0%)", "XGBoost (Best Calibration / Log-Loss: 0.132)"]
)
active_pipe = rf_pipe if "Random Forest" in model_choice else xgb_pipe

tab1, tab2 = st.tabs(["🏁 2024–2025 Grand Prix Predictor & Error Audit", "🎛️ Live 'What-If' Strategy Simulator"])

# =========================================================
# TAB 1: HISTORICAL 2024-2025 RACE AUDIT + UPSET DIAGNOSTICS
# =========================================================
with tab1:
    test_df = df[df["year"] >= 2024].copy()
    race_options = (
        test_df[["raceId", "year", "name"]]
        .drop_duplicates()
        .sort_values(["year", "raceId"], ascending=[False, False])
    )
    race_options["label"] = (
        race_options["year"].astype(str) + " — " + race_options["name"] + " (ID: " + race_options["raceId"].astype(str) + ")"
    )

    selected_label = st.selectbox("Select Unseen 2024–2025 Grand Prix:", race_options["label"].tolist())
    selected_race_id = int(race_options[race_options["label"] == selected_label]["raceId"].iloc[0])

    race_slice = test_df[test_df["raceId"] == selected_race_id].copy()
    raw_probs = active_pipe.predict_proba(race_slice[feature_cols])[:, 1]
    race_slice["Win Probability (%)"] = (raw_probs / raw_probs.sum()) * 100
    race_slice = race_slice.sort_values("Win Probability (%)", ascending=False).reset_index(drop=True)

    top_pick = race_slice.iloc[0]
    actual_winner = race_slice[race_slice["positionOrder"] == 1].iloc[0]
    driver_label_col = "code" if "code" in race_slice.columns else "surname"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model Top Pick", f"{top_pick.get(driver_label_col, 'DRV')} (Grid P{int(top_pick['grid'])})", f"{top_pick['Win Probability (%)']:.1f}% Win Prob")
    c2.metric("Actual Race Winner", f"{actual_winner.get(driver_label_col, 'DRV')}", f"Started P{int(actual_winner['grid'])}")
    c3.metric("Track Surface Temp", f"{race_slice['avg_track_temp'].iloc[0]:.1f} °C")
    c4.metric("Circuit Overtake Index", f"{race_slice['circuit_overtake_index'].iloc[0]:.2f}")

    # Automated Post-Race Diagnostic Box
    is_correct, diagnostic_notes = diagnose_race_outcome(race_slice, top_pick, actual_winner, quali_col, telem)
    if is_correct:
        st.success("✅ **Top-1 Prediction Hit!**\n\n" + "\n\n".join(f"- {note}" for note in diagnostic_notes))
    else:
        st.warning("⚠️ **Post-Race Upset & Error Diagnostic (Why the Winner Changed):**\n\n" + "\n\n".join(f"- {note}" for note in diagnostic_notes))

    fig = px.bar(
        race_slice.head(10),
        x="Win Probability (%)",
        y=driver_label_col,
        orientation="h",
        color="Win Probability (%)",
        color_continuous_scale="Reds",
        text=race_slice.head(10)["Win Probability (%)"].map(lambda x: f"{x:.1f}%"),
        title=f"Top 10 Pre-Race Win Probabilities — {selected_label}"
    )
    fig.update_layout(yaxis=dict(autorange="reversed"), showlegend=False, height=400)
    st.plotly_chart(fig, use_container_width=True)

    display_cols = [c for c in [driver_label_col, "constructor_name", "grid", quali_col, "starting_compound", "Win Probability (%)", "positionOrder"] if c in race_slice.columns]
    st.dataframe(
        race_slice[display_cols].style.format({"Win Probability (%)": "{:.2f}%", quali_col: "{:.1f}"}),
        use_container_width=True
    )

# =========================================================
# TAB 2: INTERACTIVE WHAT-IF SIMULATOR
# =========================================================
with tab2:
    st.subheader("Simulate Race Conditions & Strategy Trade-Offs")
    st.caption("Adjust P2 contender parameters against a fixed Pole Sitter (P1, 0 ms gap) to observe non-linear probability shifts.")

    col_left, col_right = st.columns([1, 1.4])
    with col_left:
        sim_quali_gap = st.slider("P2 Qualifying Pace Deficit to Pole (ms)", min_value=0, max_value=800, value=180, step=10)
        sim_overtake = st.slider("Circuit Overtaking Index (0.1 = Monaco, 0.9 = Spa)", min_value=0.10, max_value=0.95, value=0.55, step=0.05)
        sim_temp = st.slider("Track Surface Temperature (°C)", min_value=18.0, max_value=52.0, value=34.0, step=1.0)
        sim_compound = st.selectbox("Starting Tyre Compound", ["SOFT", "MEDIUM", "HARD"], index=1)
        sim_wet = st.toggle("Wet / Rain Conditions", value=False)

    sim_grid = pd.DataFrame([
        {"Driver": "P1 Pole Sitter (Baseline)", "grid": 1, quali_col: 0.0, "circuit_overtake_index": sim_overtake,
         "rolling_mech_dnf_rate": 0.04, "avg_track_temp": sim_temp, "is_wet_race": int(sim_wet), "starting_compound": "MEDIUM"},
        {"Driver": "P2 Challenger (Simulated)", "grid": 2, quali_col: float(sim_quali_gap), "circuit_overtake_index": sim_overtake,
         "rolling_mech_dnf_rate": 0.04, "avg_track_temp": sim_temp, "is_wet_race": int(sim_wet), "starting_compound": sim_compound},
        {"Driver": "P3 Front-Runner", "grid": 3, quali_col: 260.0, "circuit_overtake_index": sim_overtake,
         "rolling_mech_dnf_rate": 0.05, "avg_track_temp": sim_temp, "is_wet_race": int(sim_wet), "starting_compound": "MEDIUM"},
        {"Driver": "P4 Contender", "grid": 4, quali_col: 380.0, "circuit_overtake_index": sim_overtake,
         "rolling_mech_dnf_rate": 0.05, "avg_track_temp": sim_temp, "is_wet_race": int(sim_wet), "starting_compound": "SOFT"},
    ])

    sim_raw = active_pipe.predict_proba(sim_grid[feature_cols])[:, 1]
    sim_grid["Simulated Win Share (%)"] = (sim_raw / sim_raw.sum()) * 100

    with col_right:
        sim_fig = px.bar(
            sim_grid,
            x="Driver",
            y="Simulated Win Share (%)",
            color="Driver",
            text=sim_grid["Simulated Win Share (%)"].map(lambda x: f"{x:.1f}%"),
            title="Live Simulated Win Probability Distribution (Top 4 Contenders)"
        )
        sim_fig.update_layout(showlegend=False, yaxis_range=[0, 80], height=380)
        st.plotly_chart(sim_fig, use_container_width=True)