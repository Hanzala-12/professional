"""
eda.py  –  Exploratory Data Analysis (EDA) Script
──────────────────────────────────────────────────
Run this after preprocess.py to explore the cleaned dataset.
Generates all EDA figures into results/plots/.

Also usable inside Jupyter by running cell-by-cell.

Usage
-----
    python notebooks/eda.py
"""

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).resolve().parent.parent
PROC_DIR  = BASE_DIR / "data" / "processed"
PLOTS_DIR = BASE_DIR / "results" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = {
    0: "BENIGN", 1: "DoS/DDoS", 2: "PortScan",
    3: "Bot", 4: "WebAttack", 5: "Infiltration",
}

# ─────────────────────────────────────────────────────────────────────────────
# Section 1 – Load data
# ─────────────────────────────────────────────────────────────────────────────
logger.info("Loading clean_flows.csv …")
df = pd.read_csv(PROC_DIR / "clean_flows.csv")
logger.info("Shape: %s", df.shape)
print(df.head())
print(df.dtypes)

# Map label ints to names for plotting
df["class_name"] = df["label"].map(CLASS_NAMES)

# ─────────────────────────────────────────────────────────────────────────────
# Section 2 – Class distribution bar chart
# ─────────────────────────────────────────────────────────────────────────────
palette = sns.color_palette("tab10", 6)
counts  = df["class_name"].value_counts().sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(counts.index, counts.values, color=palette, edgecolor="white")
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 500,
            f"{val:,}", ha="center", fontsize=9)
ax.set_title("Class Distribution – CIC-IDS2017", fontsize=14, fontweight="bold")
ax.set_ylabel("Number of Flows")
ax.set_xlabel("Traffic Class")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
out = PLOTS_DIR / "eda_class_distribution.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
plt.close(fig)
logger.info("Saved %s", out)

# ─────────────────────────────────────────────────────────────────────────────
# Section 3 – Feature correlation heatmap (top 20 features)
# ─────────────────────────────────────────────────────────────────────────────
feat_cols = [c for c in df.columns if c not in ("label", "class_name",
             "Source Port", "Destination Port", "Protocol")]
corr = df[feat_cols].corr().abs()

# Select top 20 by mean absolute correlation
top20 = corr.mean().nlargest(20).index.tolist()
corr20 = df[top20].corr()

fig, ax = plt.subplots(figsize=(14, 12))
sns.heatmap(
    corr20, annot=False, cmap="coolwarm", center=0,
    linewidths=0.3, ax=ax, square=True,
)
ax.set_title("Feature Correlation Heatmap (Top 20 Features)", fontsize=13)
plt.xticks(rotation=45, ha="right", fontsize=8)
plt.yticks(fontsize=8)
plt.tight_layout()
out = PLOTS_DIR / "eda_correlation_heatmap.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
plt.close(fig)
logger.info("Saved %s", out)

# ─────────────────────────────────────────────────────────────────────────────
# Section 4 – Top-10 most discriminative features (F-statistic / ANOVA)
# ─────────────────────────────────────────────────────────────────────────────
from sklearn.feature_selection import f_classif

X = df[feat_cols].fillna(0).values
y = df["label"].values
f_vals, _ = f_classif(X, y)
feat_importance = pd.Series(f_vals, index=feat_cols).dropna().nlargest(15)

fig, ax = plt.subplots(figsize=(10, 6))
feat_importance.sort_values().plot(kind="barh", color="#4C72B0", ax=ax, edgecolor="white")
ax.set_title("Top 15 Features by ANOVA F-Statistic (Class Discriminability)", fontsize=13)
ax.set_xlabel("F-Statistic")
plt.tight_layout()
out = PLOTS_DIR / "eda_top_features.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
plt.close(fig)
logger.info("Saved %s", out)

# ─────────────────────────────────────────────────────────────────────────────
# Section 5 – Flow Duration distribution per class (log scale)
# ─────────────────────────────────────────────────────────────────────────────
if "Flow Duration" in df.columns:
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (cls_id, cls_name) in enumerate(CLASS_NAMES.items()):
        subset = df[df["label"] == cls_id]["Flow Duration"].dropna()
        subset = subset[subset > 0]
        if len(subset):
            ax.hist(np.log1p(subset), bins=60, alpha=0.5, label=cls_name, color=palette[i])
    ax.set_xlabel("log(1 + Flow Duration)")
    ax.set_ylabel("Count")
    ax.set_title("Flow Duration Distribution per Class")
    ax.legend(fontsize=8)
    plt.tight_layout()
    out = PLOTS_DIR / "eda_flow_duration_dist.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out)

# ─────────────────────────────────────────────────────────────────────────────
# Section 6 – Packet size statistics boxplot per class
# ─────────────────────────────────────────────────────────────────────────────
if "Packet Length Mean" in df.columns:
    fig, ax = plt.subplots(figsize=(10, 5))
    data_box = [
        df[df["label"] == i]["Packet Length Mean"].dropna().values
        for i in range(6)
    ]
    bp = ax.boxplot(
        data_box, patch_artist=True, notch=False,
        medianprops=dict(color="white", linewidth=2),
    )
    for patch, color in zip(bp["boxes"], palette):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_xticklabels(CLASS_NAMES.values(), rotation=15)
    ax.set_ylabel("Packet Length Mean (scaled)")
    ax.set_title("Packet Length Mean per Traffic Class")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    out = PLOTS_DIR / "eda_packet_length_boxplot.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out)

# ─────────────────────────────────────────────────────────────────────────────
# Section 7 – Missing / NaN summary
# ─────────────────────────────────────────────────────────────────────────────
missing_pct = (df[feat_cols].isna().sum() / len(df) * 100).sort_values(ascending=False)
print("\nFeatures with missing values:")
print(missing_pct[missing_pct > 0].to_string())

logger.info("✅  EDA complete. All plots saved to %s", PLOTS_DIR)
