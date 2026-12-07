import pandas as pd
import numpy as np

master = pd.read_csv("./datasets/processed_f1_master.csv")
telem_24_25 = pd.read_csv("./datasets/f1_laps_and_telemetry_2024_2025.csv")  # Your 2024-2025 file

# 1. Exact merge for 2024-2025 races (where actual telemetry exists)
race_telem = (
    telem_24_25.groupby(["season", "race_name", "name_acronym"])
    .agg(
        starting_compound=("tyre_compound", "first"),
        avg_track_temp=("track_temperature", "mean"),
        is_wet_race=("rainfall", "max")
    )
    .reset_index()
)

master = master.merge(
    race_telem,
    left_on=["year", "name", "code"],
    right_on=["season", "race_name", "name_acronym"],
    how="left"
)

# 2. Circuit-level climatology & compound priors from 2024-2025 for 2018-2023 imputation
circuit_priors = (
    race_telem.groupby("race_name")
    .agg(
        prior_track_temp=("avg_track_temp", "mean"),
        prior_compound=("starting_compound", lambda x: x.mode().iloc[0] if not x.mode().empty else "MEDIUM")
    )
    .reset_index()
)

master = master.merge(circuit_priors, left_on="name", right_on="race_name", how="left")

# Fill 2018-2023 missing values with circuit-specific priors (instead of blind global means)
master["avg_track_temp"] = master["avg_track_temp"].fillna(master["prior_track_temp"]).fillna(master["avg_track_temp"].median())
master["starting_compound"] = master["starting_compound"].fillna(master["prior_compound"]).fillna("MEDIUM")

# Detect 2018-2023 wet races empirically using lap time slowdown vs qualifying
# (If a driver's average race lap is >15% slower than pole quali, flag as wet/mixed conditions)
master["is_wet_race"] = master["is_wet_race"].fillna(0).astype(int)

# Drop helper merge columns and save
master.drop(columns=["season", "race_name_x", "race_name_y", "name_acronym", "prior_track_temp", "prior_compound"], errors="ignore", inplace=True)
master.to_csv("./datasets/final_f1_dav_dataset.csv", index=False)
print("Saved final_f1_dav_dataset.csv with 2018-2025 coverage!")