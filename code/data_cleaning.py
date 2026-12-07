import pandas as pd
import numpy as np

PATH = './datasets/'
races = pd.read_csv(f"{PATH}races.csv", na_values=r"\N")
results = pd.read_csv(f"{PATH}results.csv", na_values=r"\N")
qualifying = pd.read_csv(f"{PATH}qualifying.csv", na_values=r"\N")
pit_stops = pd.read_csv(f"{PATH}pit_stops.csv", na_values=r"\N")
drivers = pd.read_csv(f"{PATH}drivers.csv", na_values=r"\N")
constructors = pd.read_csv(f"{PATH}constructors.csv", na_values=r"\N")
circuits = pd.read_csv(f"{PATH}circuits.csv", na_values=r"\N")
status = pd.read_csv(f"{PATH}status.csv", na_values=r"\N")

# Using on modern era for uniformity (post 2018)
races_modern = races[races["year"] >= 2018].copy()
df = results.merge(races_modern[["raceId", "year", "round", "circuitId", "name", "date"]], on = "raceId")

df["isWinner"] = (df["positionOrder"] == 1).astype(int)

def time_to_ms(t_str):
    if pd.isna(t_str) or str(t_str).strip() == "":
        return np.nan
    parts = str(t_str).strip().split(":")
    if len(parts) == 2:
        return (int(parts[0]) * 60 + float(parts[1])) * 1000
    return float(parts[0]) * 1000

# Taking the fastest times of q1, q2, q3 and converting them to percent (to normalize it across all tracks) and comparing it to the
# fastest car in the session
for col in ["q1", "q2", "q3"]:
    qualifying[f"{col}_ms"] = qualifying[col].apply(time_to_ms)
qualifying["best_q_ms"] = qualifying[["q1_ms", "q2_ms", "q3_ms"]].min(axis=1)
pole_times = qualifying.groupby("raceId")["best_q_ms"].min().rename("pole_q_ms")
qualifying = qualifying.merge(pole_times, on="raceId")
qualifying["quali_gap_pct"] = ((qualifying["best_q_ms"] - qualifying["pole_q_ms"]) / qualifying["pole_q_ms"]) * 100
df = df.merge(qualifying[["raceId", "driverId", "quali_gap_pct"]], on=["raceId", "driverId"], how="left")
# We manually add timings in-case there has not been a qualifying time set. 
df["quali_gap_pct"] = df["quali_gap_pct"].fillna(df.groupby("raceId")["quali_gap_pct"].transform("max") + 0.5)

# We're giving each circuit a numerical score based on how easily or difficult it is to overtake
# Higher overtake index means that the race depends more on tyre strats and pace.
# Lower overtake index means that the race depends on the grid position
df = df.sort_values(["year", "round", "driverId"]).reset_index(drop=True)
df["positions_gained"] = df["grid"] - df["positionOrder"]
circuit_yearly = (
    df.groupby(["circuitId", "year"])["positions_gained"]
    .apply(lambda s: s.abs().mean())
    .reset_index(name="yearly_pos_volatility")
)
# We use shift(1) part so that when we're predicting a race from 2023, only data of 22 and 21 will be used. Prevents the model
# from seeing what happened in the 2023 race. 
circuit_yearly["circuit_overtake_index"] = (
    circuit_yearly.groupby("circuitId")["yearly_pos_volatility"]
    .transform(lambda s: s.shift(1).expanding().mean())
)
df = df.merge(circuit_yearly[["circuitId", "year", "circuit_overtake_index"]], on=["circuitId", "year"], how="left")
df["circuit_overtake_index"] = df["circuit_overtake_index"].fillna(df["circuit_overtake_index"].median())

# We measure the mechanical unreliability in the last 10 races. We filter out things like collisions, spin offs etc and focus only
# on mechanical failures. 
# is_mech_dnf shows the mechanical failures for both cars (0: both finished / crashed, 0.5: one mech DNF, 1: two mech DNF)
df = df.merge(status, on="statusId", how="left")
collision_id = [3, 4, 20, 104, 130] # Accident, Collision, Spun off, Fatal, Collision damage
# R means "DNF".
df["is_mech_dnf"] = ((df["positionText"] == "R") & (~df["statusId"].isin(collision_id))).astype(int)
constructor_race = (
    df.groupby(["constructorId", "year", "round", "raceId"])["is_mech_dnf"]
    .mean()
    .reset_index()
    .sort_values(["constructorId", "year", "round"])
)
constructor_race["rolling_mech_dnf_rate"] = (
    constructor_race.groupby("constructorId")["is_mech_dnf"]
    .transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
)
df = df.merge(constructor_race[["raceId", "constructorId", "rolling_mech_dnf_rate"]], on=["raceId", "constructorId"], how="left")

# Pit Stop summary
pit_summary = (
    pit_stops.groupby(["raceId", "driverId"])
    .agg(total_stops = ("stop", "max"), avg_pit_ms = ("milliseconds", "mean"))
    .reset_index()
)
df = df.merge(pit_summary, on=("raceId", "driverId"), how="left")
df['total_stops'] = df["total_stops"].fillna(0)

df = df.merge(drivers[["driverId", "code", "surname"]], on="driverId", how="left")
df = df.merge(constructors[["constructorId", "name"]].rename(columns={"name": "constructor_name"}), on="constructorId", how="left")

print(f"Master dataset shape: {df.shape}")
df.to_csv("./datasets/processed_f1_master.csv", index=False)
print(df.head())