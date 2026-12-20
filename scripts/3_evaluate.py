"""Step 3: score every model on the untouched holdout and write the comparison tables and charts."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from churn import config as C
from churn import models
from churn.data import load_processed, split_holdout
from churn.evaluate import scores

COLORS = {"CatBoost": "#257DE0", "XGBoost": "#F47230", "LightGBM": "#00B894"}
INK, MUTED, GRID = "#191919", "#666666", "#E7E7E7"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK,
    "axes.edgecolor": "#C2C2C2", "axes.labelcolor": MUTED, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 160, "savefig.bbox": "tight",
})


def save(fig, name):
    fig.savefig(C.FIGURES_DIR / f"{name}.png", facecolor="white")
    plt.close(fig)


def plot_curves(holdout, probs):
    y = holdout[C.TARGET]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for name, p in probs.items():
        fpr, tpr, _ = roc_curve(y, p)
        precision, recall, _ = precision_recall_curve(y, p)
        axes[0].plot(fpr, tpr, color=COLORS[name], lw=2, label=f"{name} ({roc_auc_score(y, p):.4f})")
        axes[1].plot(recall, precision, color=COLORS[name], lw=2, label=f"{name} ({average_precision_score(y, p):.4f})")
    axes[0].plot([0, 1], [0, 1], color="#C2C2C2", lw=1)
    axes[0].set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate", ylim=(0, 1.03))
    axes[1].set(title="Precision-recall curve", xlabel="Recall", ylabel="Precision", ylim=(0, 1.03))
    axes[0].legend(loc="lower right")
    axes[1].legend(loc="lower left")
    save(fig, "roc_and_pr_curves")


def plot_confusion(holdout, probs, thresholds):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), layout="constrained")
    for col, (ax, (name, p)) in enumerate(zip(axes, probs.items())):
        cm = confusion_matrix(holdout[C.TARGET], p >= thresholds[name])
        share = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}\n{share[i, j]:.2%}", ha="center", va="center",
                        color="white" if share[i, j] > 0.6 else INK, fontsize=11)
        ax.set_xticks([0, 1], ["Stay", "Churn"])
        ax.set_yticks([0, 1], ["Stayed", "Churned"])
        ax.grid(False)
        ax.set(title=name, xlabel="Predicted", ylabel="Actual" if col == 0 else "")
    fig.suptitle("Confusion matrices on the holdout (percentages are by row)", x=0.01, ha="left", fontsize=13, fontweight="bold")
    save(fig, "confusion_matrices")


def plot_calibration(holdout, probs):
    fig, ax = plt.subplots(figsize=(6.5, 5), layout="constrained")
    ax.plot([0, 1], [0, 1], color="#C2C2C2", lw=1)
    for name, p in probs.items():
        t = pd.DataFrame({"p": p, "y": holdout[C.TARGET].to_numpy(), "bin": np.minimum((p * 10).astype(int), 9)})
        g = t[t.groupby("bin")["p"].transform("size") >= 30].groupby("bin")[["p", "y"]].mean()
        ax.plot(g["p"], g["y"], color=COLORS[name], lw=2, marker="o", ms=5, label=name)
    ax.set(title="Calibration on the holdout", xlabel="Predicted churn probability", ylabel="Observed churn rate", xlim=(0, 1), ylim=(0, 1.03))
    ax.legend(loc="upper left")
    save(fig, "calibration")


def plot_comparison(table):
    metrics = ["Accuracy", "Precision", "Recall", "Specificity", "F1", "ROC AUC"]
    fig, ax = plt.subplots(figsize=(11, 4.4), layout="constrained")
    for i, name in enumerate(models.MODEL_NAMES):
        row = table[table["Model"] == name].iloc[0]
        x = np.arange(len(metrics)) + (i - 1) * 0.27
        ax.bar(x, row[metrics].astype(float), width=0.25, color=COLORS[name], label=name)
        for xi, v in zip(x, row[metrics]):
            ax.text(xi, v + 0.012, f"{v:.4f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(metrics)), metrics)
    ax.set_ylim(0, 1.08)
    ax.grid(axis="x", visible=False)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper right", ncols=3)
    fig.suptitle("Model comparison on the holdout", x=0.01, ha="left", fontsize=13, fontweight="bold")
    save(fig, "metric_comparison")


def plot_shap(fitted, holdout):
    sample = holdout.sample(4000, random_state=C.SEED)
    importance = {}
    for name, model in fitted.items():
        values = shap.TreeExplainer(model).shap_values(models.to_input(name, sample))
        values = values[1] if isinstance(values, list) else np.asarray(values)
        values = values[..., 1] if values.ndim == 3 else values
        share = np.abs(values).mean(axis=0)
        importance[name] = share / share.sum()
    table = pd.DataFrame(importance, index=C.FEATURES)
    table["Mean"] = table.mean(axis=1)
    table = table.sort_values("Mean")
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    for i, name in enumerate(models.MODEL_NAMES):
        ax.barh(np.arange(len(table)) + (1 - i) * 0.27, table[name], height=0.25, color=COLORS[name], label=name)
    ax.set_yticks(range(len(table)), table.index)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.set(title="Which details drive the predictions", xlabel="Share of total SHAP importance (4,000 holdout customers)")
    ax.legend(loc="lower right")
    save(fig, "shap_importance")
    table.sort_values("Mean", ascending=False).rename_axis("Feature").to_csv(C.REPORTS_DIR / "feature_importance.csv", float_format="%.4f")


def to_markdown(df, formats):
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join(formats.get(c, "{}").format(v) for c, v in r.items()) + " |" for _, r in df.iterrows())


def holdout_note(table, winner):
    accuracy = table.set_index("Model")["Accuracy"]
    best = accuracy.idxmax()
    spread = f"The three models are within {(accuracy.max() - accuracy.min()) * 100:.2f} percentage points of each other on accuracy."
    if best == winner:
        return spread
    return (f"{spread} {best} is slightly ahead here ({accuracy[best]:.2%} against {accuracy[winner]:.2%}). The choice of {winner} "
            "stands, because picking a model after seeing the holdout would make these scores biased.")


def write_report(table, cv, meta):
    winner = meta["selected_model"]
    pct = {m: "{:.2%}" for m in ("Accuracy", "Precision", "Recall", "Specificity", "F1")} | {m: "{:.4f}" for m in ("ROC AUC", "PR AUC", "Brier Score")}
    cv_out = cv.reset_index()[["Model", "cv_auc_mean", "cv_auc_std", "cv_f1", "cv_accuracy", "threshold", "training_seconds", "predict_ms_per_1000"]]
    cv_out.columns = ["Model", "ROC AUC", "Std. dev.", "F1", "Accuracy", "Threshold", "Training (s)", "Prediction (ms per 1,000)"]
    sections = [
        "# Model comparison", f"**Selected model: {winner}.** {meta['selection_reason']}",
        "All figures are generated by `scripts/2_train.py` and `scripts/3_evaluate.py`.",
        "## Cross-validation (used to choose the model)",
        f"Five folds on {meta['development_rows']:,} customers.",
        to_markdown(cv_out, {"ROC AUC": "{:.5f}", "Std. dev.": "{:.5f}", "F1": "{:.2%}", "Accuracy": "{:.2%}", "Threshold": "{:.3f}", "Training (s)": "{:.1f}", "Prediction (ms per 1,000)": "{:.2f}"}),
        "## Holdout results (scored after the choice was made)",
        f"{table['Customers'].iloc[0]:,} customers the models never saw. Specificity is the share of non-churners correctly identified.",
        to_markdown(table.drop(columns="Customers"), pct), holdout_note(table, winner), "![Model comparison](figures/metric_comparison.png)",
        "## Charts", *[f"![{t}](figures/{f}.png)" for t, f in (("ROC and precision-recall curves", "roc_and_pr_curves"), ("Confusion matrices", "confusion_matrices"), ("Calibration", "calibration"), ("SHAP importance", "shap_importance"))],
    ]
    (C.REPORTS_DIR / "MODEL_COMPARISON.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def main() -> None:
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads((C.MODELS_DIR / "metadata.json").read_text(encoding="utf-8"))
    cv = pd.read_csv(C.REPORTS_DIR / "cross_validation.csv", index_col="Model")
    _, holdout = split_holdout(load_processed())

    rows, fitted, probs = [], {}, {}
    thresholds = {n: meta["models"][n]["threshold"] for n in models.MODEL_NAMES}
    for name in models.MODEL_NAMES:
        fitted[name] = joblib.load(C.MODELS_DIR / f"{name.lower()}.joblib")
        probs[name] = models.churn_probability(name, fitted[name], holdout)
        rows.append({"Model": name, "Customers": len(holdout), **scores(holdout[C.TARGET], probs[name], thresholds[name])})

    table = pd.DataFrame(rows)
    table.to_csv(C.REPORTS_DIR / "model_metrics.csv", index=False, float_format="%.6f")
    plot_curves(holdout, probs)
    plot_confusion(holdout, probs, thresholds)
    plot_calibration(holdout, probs)
    plot_comparison(table)
    plot_shap(fitted, holdout)
    write_report(table, cv, meta)
    print(table.drop(columns="Customers").round(4).to_string(index=False))
    print(f"\nSelected model: {meta['selected_model']}")


if __name__ == "__main__":
    main()
