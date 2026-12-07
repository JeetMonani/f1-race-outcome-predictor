import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, log_loss
from xgboost import XGBClassifier
import shap

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="talk")
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.bbox"] = "tight"

FIG_DIR = "./figures/"
MODEL_DIR = "./models/"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ---------------------------------------------------------
# 1. LOAD DATASET & STANDARDIZE COLUMN NAMES
# ---------------------------------------------------------
df = pd.read_csv("./datasets/final_f1_dav_dataset.csv")

target_col = "isWinner" if "isWinner" in df.columns else "is_winner"
if target_col not in df.columns:
    df["isWinner"] = (df["positionOrder"] == 1).astype(int)
    target_col = "isWinner"

quali_col = "quali_gap_time" if "quali_gap_time" in df.columns else "quali_gap_pct"

candidate_num_features = [
    "grid",
    quali_col,
    "circuit_overtake_index",
    "rolling_mech_dnf_rate",
    "avg_track_temp",
    "is_wet_race"
]
num_features = [c for c in candidate_num_features if c in df.columns]
cat_features = [c for c in ["starting_compound"] if c in df.columns]

if "grid" in df.columns:
    df["grid"] = df["grid"].replace(0, 20)

# ---------------------------------------------------------
# 2. LEAK-FREE TEMPORAL TRAIN / TEST SPLIT (2018-2023 vs 2024-2025)
# ---------------------------------------------------------
train_df = df[df["year"] <= 2023].copy()
test_df = df[df["year"] >= 2024].copy()

X_train = train_df[num_features + cat_features]
y_train = train_df[target_col].astype(int)

X_test = test_df[num_features + cat_features]
y_test = test_df[target_col].astype(int)

# ---------------------------------------------------------
# 3. PREPROCESSING & MODEL DEFINITIONS
# ---------------------------------------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), num_features),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), cat_features)
    ]
)

pos_weight = (len(y_train) - y_train.sum()) / max(y_train.sum(), 1)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, max_depth=6, min_samples_leaf=5, class_weight="balanced", random_state=42
    ),
    "XGBoost": XGBClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=pos_weight,
        eval_metric="logloss",
        random_state=42
    )
}

# ---------------------------------------------------------
# 4. RACE-LEVEL RANKING EVALUATION (INCLUDING POLE BASELINE)
# ---------------------------------------------------------
def evaluate_race_predictions(eval_df, probs):
    temp = eval_df[["raceId", target_col]].copy()
    temp["win_prob"] = probs
    temp["norm_prob"] = temp["win_prob"] / temp.groupby("raceId")["win_prob"].transform("sum")

    top1_hits, top3_hits, total_races = 0, 0, 0
    for _, race_grp in temp.groupby("raceId"):
        if race_grp[target_col].sum() == 0:
            continue
        total_races += 1
        ranked = race_grp.sort_values("norm_prob", ascending=False)
        if ranked.iloc[0][target_col] == 1:
            top1_hits += 1
        if ranked.head(3)[target_col].sum() >= 1:
            top3_hits += 1

    return {
        "Top-1 Winner Acc (%)": (top1_hits / total_races) * 100,
        "Top-3 Podium Hit (%)": (top3_hits / total_races) * 100,
        "ROC-AUC": roc_auc_score(temp[target_col], temp["norm_prob"]),
        "Log-Loss": log_loss(temp[target_col], np.clip(temp["norm_prob"], 1e-6, 1 - 1e-6))
    }

results = []

# Domain Heuristic Baseline: Rank strictly by starting grid (P1 -> P2 -> P3)
grid_scores = 1.0 / test_df["grid"].clip(lower=1)
pole_metrics = evaluate_race_predictions(test_df, grid_scores)
pole_metrics["Model"] = "Pole Heuristic (Grid)"
results.append(pole_metrics)

fitted_pipelines = {}
for name, clf in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", clf)])
    pipe.fit(X_train, y_train)
    fitted_pipelines[name] = pipe

    test_probs = pipe.predict_proba(X_test)[:, 1]
    metrics = evaluate_race_predictions(test_df, test_probs)
    metrics["Model"] = name
    results.append(metrics)

results_df = pd.DataFrame(results)[["Model", "Top-1 Winner Acc (%)", "Top-3 Podium Hit (%)", "ROC-AUC", "Log-Loss"]]
print("=== BENCHMARK COMPARISON ON UNSEEN 2024–2025 SEASONS ===")
print(results_df.to_string(index=False))
results_df.to_csv("./datasets/model_evaluation_summary.csv", index=False)

# Save production artifact bundle for Streamlit app
artifact_bundle = {
    "rf_pipeline": fitted_pipelines["Random Forest"],
    "xgb_pipeline": fitted_pipelines["XGBoost"],
    "num_features": num_features,
    "cat_features": cat_features,
    "quali_col": quali_col,
    "target_col": target_col
}
joblib.dump(artifact_bundle, f"{MODEL_DIR}f1_race_predictor_bundle.joblib")
print(f"\nSaved serialized model bundle to {MODEL_DIR}f1_race_predictor_bundle.joblib")

# ---------------------------------------------------------
# 5. FIGURE 6: UPDATED MODEL COMPARISON CHART (WITH POLE BASELINE)
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))

hit_melted = results_df.melt(
    id_vars="Model",
    value_vars=["Top-1 Winner Acc (%)", "Top-3 Podium Hit (%)"],
    var_name="Metric",
    value_name="Percentage"
)
sns.barplot(
    data=hit_melted, x="Model", y="Percentage", hue="Metric",
    palette=["#E10600", "#1E90FF"], edgecolor="black", ax=axes[0]
)
axes[0].set_ylim(0, 108)
axes[0].set_ylabel("Race Prediction Accuracy (%)")
axes[0].set_title("A. Race Winner Ranking vs. Pole Baseline (2024–2025)")
axes[0].tick_params(axis="x", rotation=15)
for container in axes[0].containers:
    axes[0].bar_label(container, fmt="%.1f%%", padding=3, fontsize=9)

sns.barplot(
    data=results_df, x="Model", y="ROC-AUC",
    palette=["#999999", "#555555", "#2E8B57", "#FF8C00"], edgecolor="black", ax=axes[1]
)
axes[1].set_ylim(0.5, 1.0)
axes[1].set_ylabel("ROC-AUC Score")
axes[1].set_title("B. Probabilistic Discrimination (ROC-AUC)")
axes[1].tick_params(axis="x", rotation=15)
for container in axes[1].containers:
    axes[1].bar_label(container, fmt="%.3f", padding=3, fontsize=9)

plt.tight_layout()
plt.savefig(f"{FIG_DIR}06_model_comparison_metrics.png")
plt.close()