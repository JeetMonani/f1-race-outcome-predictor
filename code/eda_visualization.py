import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Styling
sns.set_theme(style="whitegrid", context="talk")
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.bbox"] = "tight"

FIG_DIR = './figures/'
os.makedirs(FIG_DIR, exist_ok=True)

df = pd.read_csv('./datasets/final_f1_dav_dataset.csv')
telem = pd.read_csv('./datasets/f1_laps_and_telemetry_2024_2025.csv')

# Checks if the telemetry dataset has columns other than race data
# If it does then we filter it out to keep only race data so that we dont use other timings 
if "session_type" in telem.columns:
    telem = telem[telem['session_type'].str.upper().str.contains("RACE", na=False)].copy()

# standardises all the column names
col_map = {}
for c in telem.columns:
    cl = c.lower()
    if "compound" in cl:
        col_map["compound"] = c
    elif cl in ["lap_duration", "lap_time", "laptime", "duration"]:
        col_map["lap_time"] = c
    elif cl in ["lap_number", "lap"]:
        col_map["lap_num"] = c
    elif cl in ["tyre_life", "stint_lap", "tyre_age"]:
        col_map["tyre_age"] = c
    elif cl in ["stint", "stint_number"]:
        col_map["stint"] = c

# Picks one particular grand prix to be the race for visualization
sample_gp = telem["race_name"].dropna().unique()[0]
sample_season = telem[telem["race_name"] == sample_gp]["season"].max()
r_telem = telem[(telem["race_name"] == sample_gp) & (telem["season"] == sample_season)].copy()

# ---------------------------------------------------------
# CHART 1: Tyre Compound Stint Strategy (Sorted P1 to P10)
# ---------------------------------------------------------
finish_stats = (
    r_telem.groupby("name_acronym") # groups all laps by drivers 
    .agg(
        total_laps=(col_map["lap_num"], "max"), # stores the total laps of each driver
        total_time=(col_map["lap_time"], "sum") if "lap_time" in col_map else (col_map["lap_num"], "count") 
        # adds all the lap times of the drivers 
    )
    .sort_values(by=["total_laps", "total_time"], ascending=[False, True]) # sorting values by both number of laps and times
    .reset_index()
)

# keeping only top 10 drivers and assigning them a rank
top10_stats = finish_stats.head(10).copy()
top10_stats["pos"] = range(1, len(top10_stats) + 1)

driver_order = top10_stats["name_acronym"].tolist()
label_map = dict(zip(
    top10_stats["name_acronym"],
    "P" + top10_stats["pos"].astype(str) + " - " + top10_stats["name_acronym"]
))
compound_palette = {
    "SOFT": "#E10600",
    "MEDIUM": "#FFD700",
    "HARD": "#F0F0F0",
    "INTERMEDIATE": "#39B54A",
    "WET": "#0067FF"
}

fig, ax = plt.subplots(figsize=(12, 6))
for drv in driver_order:
    d_laps = r_telem[r_telem["name_acronym"] == drv].sort_values(col_map["lap_num"])
    if "stint" in col_map:
        d_laps["stint_id"] = d_laps[col_map["stint"]]
    else:
        d_laps["stint_id"] = (d_laps[col_map["compound"]] != d_laps[col_map["compound"]].shift()).cumsum()

    for _, stint_grp in d_laps.groupby("stint_id"):
        comp = str(stint_grp[col_map["compound"]].iloc[0]).upper()
        start_l = stint_grp[col_map["lap_num"]].min() - 1
        length = len(stint_grp)
        ax.barh(
            y=label_map[drv],
            width=length,
            left=start_l,
            color=compound_palette.get(comp, "#999999"),
            edgecolor="black",
            height=0.65,
            label=comp
        )

ax.invert_yaxis()
ax.set_xlabel("Lap Number")
ax.set_ylabel("Finishing Position & Driver (Top 10)")
ax.set_title(f"1. Tyre Compound Stint Strategy — {sample_season} {sample_gp}")
handles, labels = ax.get_legend_handles_labels()
by_label = dict(zip(labels, handles))
ax.legend(by_label.values(), by_label.keys(), title="Pirelli Compound", loc="lower right")
plt.savefig(f"{FIG_DIR}01_real_compound_stint_gantt.png")
plt.close()

# ---------------------------------------------------------
# CHART 2: Compound Degradation Curve (Tyre Age vs. Clean Lap Time)
# ---------------------------------------------------------
if "lap_time" in col_map:
    deg_df = r_telem.copy()
    if "is_neutralized_lap" in deg_df.columns:
        deg_df = deg_df[deg_df["is_neutralized_lap"] == False]
    
    med_lap = deg_df[col_map["lap_time"]].median()
    deg_df = deg_df[deg_df[col_map["lap_time"]].between(med_lap * 0.90, med_lap * 1.07)].copy()

    if "tyre_age" not in col_map:
        deg_df["stint_id"] = (deg_df[col_map["compound"]] != deg_df.groupby("name_acronym")[col_map["compound"]].shift()).cumsum()
        deg_df["calc_tyre_age"] = deg_df.groupby(["name_acronym", "stint_id"]).cumcount() + 1
        age_col = "calc_tyre_age"
    else:
        age_col = col_map["tyre_age"]

    deg_df["Compound"] = deg_df[col_map["compound"]].str.upper()
    dry_df = deg_df[deg_df["Compound"].isin(["SOFT", "MEDIUM", "HARD"])]

    plt.figure(figsize=(11, 6))
    for comp in ["SOFT", "MEDIUM", "HARD"]:
        sub = dry_df[dry_df["Compound"] == comp]
        if len(sub) > 5:
            c_hex = "#888888" if comp == "HARD" else compound_palette[comp]
            sns.regplot(
                data=sub,
                x=age_col,
                y=col_map["lap_time"],
                scatter=False,
                line_kws={"color": c_hex, "linewidth": 3},
                label=comp
            )
    plt.xlabel("Tyre Age (Laps on Current Set)")
    plt.ylabel("Clean Race Lap Time (Seconds)")
    plt.title(f"2. Pirelli Compound Degradation Slopes — {sample_season} {sample_gp}")
    plt.legend(title="Compound")
    plt.savefig(f"{FIG_DIR}02_compound_degradation_slopes.png")
    plt.close()

# ---------------------------------------------------------
# CHART 3: Track Temperature & Weather Impact on Lap Pace
# ---------------------------------------------------------
if "track_temperature" in telem.columns and "lap_time" in col_map:
    weather_df = telem.copy()
    if "is_neutralized_lap" in weather_df.columns:
        weather_df = weather_df[weather_df["is_neutralized_lap"] == False]
    
    gp_medians = weather_df.groupby(["season", "race_name"])[col_map["lap_time"]].transform("median")
    weather_df["pace_ratio_pct"] = (weather_df[col_map["lap_time"]] / gp_medians) * 100
    weather_df = weather_df[weather_df["pace_ratio_pct"].between(95, 115)].copy()
    weather_df["Condition"] = np.where(weather_df["rainfall"] > 0, "Wet / Rain", "Dry Track")

    plt.figure(figsize=(11, 6))
    sns.scatterplot(
        data=weather_df.sample(min(4000, len(weather_df)), random_state=42),
        x="track_temperature",
        y="pace_ratio_pct",
        hue="Condition",
        palette={"Dry Track": "#FF8C00", "Wet / Rain": "#0067FF"},
        alpha=0.35,
        s=30
    )
    plt.axhline(100, color="black", linestyle="--", linewidth=1, label="Circuit Median Pace (100%)")
    plt.xlabel("Track Surface Temperature (°C)")
    plt.ylabel("Normalized Lap Pace (% of Circuit Median)")
    plt.title("3. Track Temperature & Rainfall Impact on Race Pace (2024–2025 Telemetry)")
    plt.legend()
    plt.savefig(f"{FIG_DIR}03_track_temp_weather_pace.png")
    plt.close()

# ---------------------------------------------------------
# CHART 4: Qualifying Pace vs. Finish Position by Circuit Overtake Archetype (2018-2025)
# ---------------------------------------------------------
median_overtake = df["circuit_overtake_index"].median()
df["track_archetype"] = np.where(
    df["circuit_overtake_index"] < median_overtake,
    "Low-Overtake (Monaco / Singapore / Hungary)",
    "High-Overtake (Spa / Monza / Bahrain)"
)
plot_df = df[df["quali_gap_time"] <= 4.0].copy()

g = sns.lmplot(
    data=plot_df,
    x="quali_gap_time",
    y="positionOrder",
    hue="track_archetype",
    scatter_kws={"alpha": 0.25, "s": 25},
    height=6,
    aspect=1.6
)
g.set_axis_labels("Qualifying Pace Delta (% Gap to Pole)", "Finishing Position (1 = Winner)")
plt.title("4. Qualifying Pace vs. Race Finish by Circuit Archetype (2018–2025)")
plt.savefig(f"{FIG_DIR}04_quali_vs_finish_archetype.png")
plt.close()

# ---------------------------------------------------------
# CHART 5: Empirical Win Rate by Starting Compound & Track Temp Tier (2018-2025)
# ---------------------------------------------------------
df["temp_tier"] = pd.cut(
    df["avg_track_temp"],
    bins=[0, 30, 38, 100],
    labels=["Cool (<30°C)", "Moderate (30–38°C)", "Hot (>38°C)"],
    include_lowest=True
)
comp_win = df[df["starting_compound"].isin(["SOFT", "MEDIUM", "HARD"])].pivot_table(
    index="starting_compound",
    columns="temp_tier",
    values="isWinner",
    aggfunc="mean",
    observed=False
) * 100

plt.figure(figsize=(9, 6))
sns.heatmap(comp_win, annot=True, fmt=".2f", cmap="YlOrRd", cbar_kws={"label": "Win Rate (%)"})
plt.xlabel("Track Surface Temperature Regime")
plt.ylabel("Starting Tyre Compound")
plt.title("5. Race Win Rate (%) — Starting Compound vs. Track Temperature (2018–2025)")
plt.savefig(f"{FIG_DIR}05_compound_vs_temp_win_heatmap.png")
plt.close()

print(f"All 5 hybrid DAV visualizations saved to {FIG_DIR}")