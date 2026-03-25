import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec, seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import confusion_matrix

# ─────────────────────────────────────────────────────────────────────────────
# CSV columns (actual):
#   timestamp, accX, accY, accZ, magnitude,
#   activity, anomaly, fall_detected, source,
#   heart_rate, hrv, spo2
#
# NOTE: no gyroX/Y/Z in cleaned_sensor_data.csv — all gyro references removed.
# server.py captures gyro from phone/synthetic; absent only in the historical
# training file. The server CSV logger writes heart_rate/hrv/spo2 = 0 by
# default when those fields are not yet available — ml.py handles both cases.
# ─────────────────────────────────────────────────────────────────────────────

RAW_FEATURE_COLS = ["accX", "accY", "accZ", "magnitude",
                    "heart_rate", "hrv", "spo2"]

LABEL_COLS = ["anomaly", "fall_detected", "activity_label", "activity_enc"]
DROP_COLS  = ["timestamp", "source"]


# ── 1. Load & preprocess ──────────────────────────────────────────────────────

def load_and_preprocess(filepath):
    df = pd.read_csv(filepath)
    df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True)

    # Add missing vital columns with sensible defaults so the model works
    # whether the file is cleaned_sensor_data.csv or sensor_training_data.csv
    for col, default in [("heart_rate", 70.0), ("hrv", 50.0), ("spo2", 97.0)]:
        if col not in df.columns:
            df[col] = default

    df.fillna(df.median(numeric_only=True), inplace=True)

    # Preserve string label before encoding
    df["activity_label"] = df["activity"]
    le = LabelEncoder()
    df["activity_enc"] = le.fit_transform(df["activity"])
    df.drop(columns=["activity"], inplace=True)

    feature_cols = [c for c in df.columns if c not in LABEL_COLS]
    scaler = StandardScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])

    return df, scaler, feature_cols, le


# ── 2. Feature engineering ────────────────────────────────────────────────────

def engineer_features(df, raw_df):
    """
    Build rolling-window and domain-specific deviation features.
    raw_df must contain original (unscaled) sensor values.
    """
    r = raw_df.copy()
    WINDOW = 5

    # Add missing vitals to raw_df as well
    for col, default in [("heart_rate", 70.0), ("hrv", 50.0), ("spo2", 97.0)]:
        if col not in r.columns:
            r[col] = default

    r["motion_intensity"] = r["magnitude"].rolling(WINDOW, min_periods=1).mean()
    r["acc_stability"]    = (r[["accX", "accY", "accZ"]]
                              .rolling(WINDOW, min_periods=1).var()
                              .sum(axis=1))
    r["hr_deviation"]     = (r["heart_rate"] - 70).abs()
    r["hrv_deviation"]    = (r["hrv"] - 50).abs()
    r["spo2_deviation"]   = (r["spo2"] - 97).abs()
    r["impact_flag"]      = (r["activity"] == "impact").astype(int)

    engineered_cols = [
        "motion_intensity", "acc_stability",
        "hr_deviation", "hrv_deviation",
        "spo2_deviation", "impact_flag",
    ]

    scaler_eng = StandardScaler()
    df[engineered_cols] = scaler_eng.fit_transform(r[engineered_cols])

    return df, engineered_cols, r


# ── 3. Train Isolation Forest ─────────────────────────────────────────────────

def train_isolation_forest(df, feature_cols, engineered_cols):
    all_features  = feature_cols + engineered_cols
    X             = df[all_features].values
    anomaly_rate  = df["anomaly"].mean()
    contamination = max(0.01, min(round(float(anomaly_rate), 3), 0.5))
    print(f"[model] Contamination = {contamination:.3f}  "
          f"({df['anomaly'].sum()} anomalies / {len(df)} total)")

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        max_features=0.8,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X)
    return model, all_features


# ── 4. Predict & evaluate ─────────────────────────────────────────────────────

def predict_and_evaluate(model, df, all_features):
    X        = df[all_features].values
    raw_pred = model.predict(X)                    # +1 normal / -1 anomaly
    df["predicted_anomaly"] = (raw_pred == -1).astype(int)

    raw_scores = model.decision_function(X)
    df["anomaly_score"] = (
        1 - (raw_scores - raw_scores.min())
            / (raw_scores.max() - raw_scores.min())
    )

    cm = confusion_matrix(df["fall_detected"].values,
                          df["predicted_anomaly"].values)

    print("\n[eval] Confusion matrix  (fall_detected  vs  predicted_anomaly):")
    print(cm)
    if cm.shape == (2, 2):
        tp, fn, fp = cm[1, 1], cm[1, 0], cm[0, 1]
        print(f"       Falls caught : {tp}  |  Missed : {fn}  |  False alarms : {fp}")
    return df, cm


# ── 5. Risk scoring ───────────────────────────────────────────────────────────

def compute_risk_score(df, raw_df):
    def norm(s):
        mn, mx = s.min(), s.max()
        return (s - mn) / (mx - mn + 1e-9)

    r = raw_df.copy()
    for col, default in [("heart_rate", 70.0), ("hrv", 50.0), ("spo2", 97.0)]:
        if col not in r.columns:
            r[col] = default

    risk = (
        0.40 * df["anomaly_score"]
        + 0.25 * norm(r["magnitude"])
        + 0.15 * norm((r["heart_rate"] - 70).abs())
        + 0.10 * norm((r["hrv"] - 50).abs())
        + 0.10 * norm((r["spo2"] - 97).abs())
    )
    df["risk_score"] = (risk * 100).clip(0, 100).round(1)
    df["risk_tier"]  = pd.cut(
        df["risk_score"],
        bins=[0, 30, 60, 80, 100],
        labels=["Low", "Moderate", "High", "Critical"],
        include_lowest=True,
    )
    return df


# ── 6. Visualise ──────────────────────────────────────────────────────────────

def visualize(df, cm, save_path):
    idx = np.arange(len(df))

    fig = plt.figure(figsize=(22, 16))
    fig.patch.set_facecolor("#f5f4f0")
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.34)

    def style_ax(ax, title, xlabel="Sample index", ylabel=""):
        ax.set_facecolor("#ffffff")
        ax.set_title(title, fontsize=11, fontweight="bold", pad=9, color="#1a1916")
        ax.set_xlabel(xlabel, fontsize=9, color="#6b6960")
        ax.set_ylabel(ylabel, fontsize=9, color="#6b6960")
        ax.tick_params(labelsize=8, colors="#6b6960")
        for sp in ax.spines.values():
            sp.set_edgecolor("#e2e0d8")

    # ── Panel 1: Anomaly score + true anomaly markers ──
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.plot(idx, df["anomaly_score"], color="#1a1916", linewidth=0.9, label="Anomaly Score")
    ax1.fill_between(idx, df["anomaly_score"], alpha=0.07, color="#1a1916")
    anom_mask = df["anomaly"] == 1
    if anom_mask.any():
        ax1.scatter(idx[anom_mask.values], df.loc[anom_mask, "anomaly_score"],
                    color="#c0392b", s=22, zorder=5, label="True anomaly")
    ax1.axhline(0.5, color="#d35400", linewidth=0.8, linestyle="--",
                alpha=0.6, label="Decision boundary")
    ax1.legend(fontsize=8, framealpha=0.7)
    style_ax(ax1, "Isolation Forest — Anomaly Score", ylabel="Score (0 = normal · 1 = extreme)")

    # ── Panel 2: Risk score scatter ──
    ax2 = fig.add_subplot(gs[1, :2])
    colors_map = df["anomaly"].map({0: "#1e7a4a", 1: "#c0392b"})
    ax2.scatter(idx, df["risk_score"], c=colors_map.values, s=8, alpha=0.75)
    ax2.axhline(60, color="#1e4a8a", linewidth=0.7, linestyle="--", alpha=0.5, label="Moderate (60)")
    ax2.axhline(80, color="#c0392b", linewidth=0.7, linestyle="--", alpha=0.5, label="High (80)")
    ax2.legend(fontsize=8, framealpha=0.7)
    style_ax(ax2, "Risk Score  (green = normal · red = anomaly)", ylabel="Score (0–100)")

    # ── Panel 3: Confusion matrix ──
    ax3 = fig.add_subplot(gs[0, 2])
    sns.heatmap(cm, annot=True, fmt="d", ax=ax3, cmap="RdYlGn_r",
                xticklabels=["Normal", "Anomaly"],
                yticklabels=["No Fall", "Fall"],
                linewidths=0.8, linecolor="#f5f4f0", annot_kws={"size": 13})
    ax3.set_title("Confusion Matrix\n(fall_detected vs predicted)",
                  fontsize=10, fontweight="bold", pad=8, color="#1a1916")
    ax3.tick_params(labelsize=9)

    # ── Panel 4: Risk tier donut ──
    ax4 = fig.add_subplot(gs[1, 2])
    tier_counts = df["risk_tier"].value_counts().reindex(
        ["Low", "Moderate", "High", "Critical"], fill_value=0)
    tier_colors = ["#1e7a4a", "#1e4a8a", "#d35400", "#c0392b"]
    non_zero = tier_counts[tier_counts > 0]
    wedges, texts, autotexts = ax4.pie(
        non_zero.values, labels=non_zero.index,
        colors=[tier_colors[list(tier_counts.index).index(l)] for l in non_zero.index],
        autopct="%1.0f%%", startangle=140, pctdistance=0.78,
        wedgeprops={"linewidth": 2, "edgecolor": "#f5f4f0"},
    )
    for t in texts:     t.set_fontsize(9)
    for t in autotexts: t.set_fontsize(8)
    ax4.add_patch(plt.Circle((0, 0), 0.48, color="#f5f4f0"))
    ax4.set_title("Risk Tier Distribution",
                  fontsize=10, fontweight="bold", pad=8, color="#1a1916")

    # ── Panel 5: Activity breakdown ──
    ax5 = fig.add_subplot(gs[2, :2])
    act_counts = df["activity_label"].value_counts()
    act_colors = {
        "walking": "#1e7a4a", "running": "#d35400",
        "sitting": "#1e4a8a", "impact":  "#c0392b",
        "free_fall": "#8e44ad", "unknown": "#a8a69e",
    }
    bars = ax5.bar(
        act_counts.index, act_counts.values,
        color=[act_colors.get(a, "#6b6960") for a in act_counts.index],
        edgecolor="#f5f4f0", linewidth=1.4,
    )
    for bar, val in zip(bars, act_counts.values):
        ax5.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4,
                 str(val), ha="center", va="bottom", fontsize=9, color="#1a1916",
                 fontweight="bold")
    style_ax(ax5, "Activity Breakdown", xlabel="Activity", ylabel="Count")

    # ── Panel 6: Vital-sign deviation (mean of standardised values) ──
    ax6 = fig.add_subplot(gs[2, 2])
    dev_data = {}
    for col, lbl in [("hr_deviation", "HR dev"), ("hrv_deviation", "HRV dev"),
                     ("spo2_deviation", "SpO₂ dev")]:
        dev_data[lbl] = float(df[col].mean()) if col in df.columns else 0.0
    ax6.bar(list(dev_data.keys()), list(dev_data.values()),
            color=["#c0392b", "#1e4a8a", "#1e7a4a"],
            edgecolor="#f5f4f0", linewidth=1.4)
    style_ax(ax6, "Avg Vital-Sign Deviation\n(standardised units)", xlabel="", ylabel="|deviation|")

    plt.suptitle("SHRAVAN — Isolation Forest ML Dashboard",
                 fontsize=15, fontweight="bold", color="#1a1916", y=1.01)

    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"[viz] Dashboard saved → {save_path}")


# ── 7. Main ───────────────────────────────────────────────────────────────────

def main(filepath):
    print(f"[data] Loading {filepath}")
    raw_df = pd.read_csv(filepath)
    raw_df.drop(columns=[c for c in DROP_COLS if c in raw_df.columns],
                errors="ignore", inplace=True)

    df, scaler, feature_cols, le = load_and_preprocess(filepath)
    df, engineered_cols, raw_with_eng = engineer_features(df, raw_df)

    model, all_features = train_isolation_forest(df, feature_cols, engineered_cols)
    df, cm              = predict_and_evaluate(model, df, all_features)
    df                  = compute_risk_score(df, raw_df)

    visualize(df, cm, "shravan_dashboard.png")

    import joblib
    joblib.dump(model,  "shravan_model.pkl")
    joblib.dump(scaler, "shravan_scaler.pkl")
    print("[model] Saved shravan_model.pkl  shravan_scaler.pkl")

    out_cols = ["anomaly", "fall_detected", "activity_label",
                "anomaly_score", "predicted_anomaly", "risk_score", "risk_tier"]
    df[out_cols].to_csv("shravan_results.csv", index=False)
    print("[results] Saved shravan_results.csv")

    print("\n── Summary ─────────────────────────────────────────")
    print(f"  Total samples       : {len(df)}")
    print(f"  True anomalies      : {df['anomaly'].sum()}")
    print(f"  Predicted anomalies : {df['predicted_anomaly'].sum()}")
    print(f"  Fall events         : {df['fall_detected'].sum()}")
    print(f"  Avg risk score      : {df['risk_score'].mean():.1f}")
    print(f"\n  Risk tier breakdown:")
    print(df["risk_tier"].value_counts().to_string())

    return df, model


if __name__ == "__main__":
    df_result, model = main("cleaned_sensor_data.csv")
