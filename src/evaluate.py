"""
Evaluation Module
==================
Comprehensive evaluation metrics, confusion matrices,
error analysis, and model comparison for POS tagging.
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter, defaultdict
from typing import List, Dict, Tuple, Optional

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

# Try importing seqeval for sequence labeling metrics
try:
    from seqeval.metrics import (
        accuracy_score as seq_accuracy,
        precision_score as seq_precision,
        recall_score as seq_recall,
        f1_score as seq_f1,
        classification_report as seq_report,
    )
    HAS_SEQEVAL = True
except ImportError:
    HAS_SEQEVAL = False
    print("Warning: seqeval not installed. Sequence-level metrics will be unavailable.")


# ─── Plot Styling ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.figsize": (12, 8),
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
})

sns.set_style("whitegrid")
PALETTE = sns.color_palette("husl", 14)


# ─── Token-Level Metrics ─────────────────────────────────────────────────────

def flatten_predictions(y_true: List[List[str]],
                        y_pred: List[List[str]]) -> Tuple[List, List]:
    """Flatten nested lists of tags for sklearn metrics."""
    flat_true = [tag for sent in y_true for tag in sent]
    flat_pred = [tag for sent in y_pred for tag in sent]
    return flat_true, flat_pred


def compute_metrics(y_true: List[List[str]],
                    y_pred: List[List[str]],
                    verbose: bool = True) -> Dict:
    """
    Compute comprehensive evaluation metrics.
    
    Returns dict with accuracy, precision, recall, F1 (macro & weighted).
    """
    flat_true, flat_pred = flatten_predictions(y_true, y_pred)

    # Filter out padding
    filtered = [(t, p) for t, p in zip(flat_true, flat_pred)
                if t not in ("<PAD>", "O")]
    if filtered:
        flat_true, flat_pred = zip(*filtered)
    else:
        flat_true, flat_pred = [], []

    # Accuracy
    acc = accuracy_score(flat_true, flat_pred)

    # Precision, Recall, F1
    labels = sorted(set(flat_true) | set(flat_pred))
    labels = [l for l in labels if l not in ("<PAD>", "O")]

    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        flat_true, flat_pred, labels=labels, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        flat_true, flat_pred, labels=labels, average="weighted", zero_division=0
    )

    results = {
        "accuracy": acc,
        "precision_macro": p_macro,
        "recall_macro": r_macro,
        "f1_macro": f1_macro,
        "precision_weighted": p_weighted,
        "recall_weighted": r_weighted,
        "f1_weighted": f1_weighted,
        "num_tokens": len(flat_true),
    }

    if verbose:
        print(f"\n{'='*60}")
        print("Evaluation Results")
        print(f"{'='*60}")
        print(f"  Accuracy:           {acc:.4f}")
        print(f"  Precision (macro):  {p_macro:.4f}")
        print(f"  Recall (macro):     {r_macro:.4f}")
        print(f"  F1 (macro):         {f1_macro:.4f}")
        print(f"  F1 (weighted):      {f1_weighted:.4f}")
        print(f"  Total tokens:       {len(flat_true)}")

    return results


def per_tag_report(y_true: List[List[str]],
                   y_pred: List[List[str]],
                   verbose: bool = True) -> str:
    """
    Generate per-tag precision/recall/F1 report.
    
    Returns the classification report string.
    """
    flat_true, flat_pred = flatten_predictions(y_true, y_pred)

    # Filter padding
    filtered = [(t, p) for t, p in zip(flat_true, flat_pred)
                if t not in ("<PAD>", "O")]
    if filtered:
        flat_true, flat_pred = zip(*filtered)
    else:
        return "No valid predictions to evaluate."

    labels = sorted(set(flat_true) | set(flat_pred))
    labels = [l for l in labels if l not in ("<PAD>", "O")]

    report = classification_report(
        flat_true, flat_pred, labels=labels, digits=4, zero_division=0
    )

    if verbose:
        print(f"\nPer-Tag Classification Report:\n{report}")

    return report


# ─── Sequence-Level Metrics (seqeval) ────────────────────────────────────────

def sequence_eval(y_true: List[List[str]],
                  y_pred: List[List[str]],
                  verbose: bool = True) -> Dict:
    """
    Compute sequence-level metrics using seqeval.
    
    Note: seqeval is designed for NER-style IOB tags. For flat POS tags,
    we wrap them in a simple format for compatibility.
    """
    if not HAS_SEQEVAL:
        print("seqeval not available. Skipping sequence metrics.")
        return {}

    # seqeval expects lists of lists (already in right format)
    try:
        acc = seq_accuracy(y_true, y_pred)
        precision = seq_precision(y_true, y_pred, average="weighted", zero_division=0)
        recall = seq_recall(y_true, y_pred, average="weighted", zero_division=0)
        f1 = seq_f1(y_true, y_pred, average="weighted", zero_division=0)

        results = {
            "seq_accuracy": acc,
            "seq_precision": precision,
            "seq_recall": recall,
            "seq_f1": f1,
        }

        if verbose:
            print(f"\nSequence-Level Metrics (seqeval):")
            print(f"  Accuracy:  {acc:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall:    {recall:.4f}")
            print(f"  F1:        {f1:.4f}")

        return results

    except Exception as e:
        print(f"seqeval evaluation failed: {e}")
        return {}


# ─── Confusion Matrix ────────────────────────────────────────────────────────

def plot_confusion_matrix(y_true: List[List[str]],
                          y_pred: List[List[str]],
                          save_path: str = None,
                          title: str = "Confusion Matrix",
                          normalize: bool = True):
    """
    Plot and optionally save a confusion matrix heatmap.
    """
    flat_true, flat_pred = flatten_predictions(y_true, y_pred)

    # Filter padding
    filtered = [(t, p) for t, p in zip(flat_true, flat_pred)
                if t not in ("<PAD>", "O")]
    if filtered:
        flat_true, flat_pred = zip(*filtered)
    else:
        print("No valid data for confusion matrix.")
        return

    labels = sorted(set(flat_true) | set(flat_pred))
    labels = [l for l in labels if l not in ("<PAD>", "O")]

    cm = confusion_matrix(flat_true, flat_pred, labels=labels)

    if normalize:
        cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)
        cm_norm = np.nan_to_num(cm_norm)
    else:
        cm_norm = cm

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f" if normalize else "d",
        xticklabels=labels, yticklabels=labels,
        cmap="YlOrRd", ax=ax, linewidths=0.5,
        cbar_kws={"label": "Proportion" if normalize else "Count"},
    )
    ax.set_xlabel("Predicted Tag")
    ax.set_ylabel("True Tag")
    ax.set_title(title)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Confusion matrix saved to {save_path}")

    plt.close(fig)


# ─── Error Analysis ──────────────────────────────────────────────────────────

def error_analysis(y_true: List[List[str]],
                   y_pred: List[List[str]],
                   sentences: List[List[Tuple]],
                   save_path: str = None,
                   verbose: bool = True) -> Dict:
    """
    Perform detailed error analysis.
    
    Identifies:
    - Most common confusion pairs
    - Errors specific to code-switching points
    - Errors by language
    - Errors by sentence position
    """
    confusion_pairs = Counter()
    lang_errors = defaultdict(Counter)
    switch_errors = Counter()
    position_errors = defaultdict(int)
    total_by_position = defaultdict(int)
    tag_error_rate = defaultdict(lambda: {"correct": 0, "total": 0})

    for sent, true_tags, pred_tags in zip(sentences, y_true, y_pred):
        for i, (token_info, true_tag, pred_tag) in enumerate(zip(sent, true_tags, pred_tags)):
            if true_tag in ("<PAD>", "O"):
                continue

            token = token_info[0]
            lang = token_info[1] if len(token_info) > 1 else "unk"

            tag_error_rate[true_tag]["total"] += 1

            if true_tag != pred_tag:
                confusion_pairs[(true_tag, pred_tag)] += 1
                lang_errors[lang][(true_tag, pred_tag)] += 1

                # Check if error at code-switching boundary
                if i > 0:
                    prev_lang = sent[i - 1][1] if len(sent[i - 1]) > 1 else "unk"
                    if prev_lang != lang and prev_lang != "univ" and lang != "univ":
                        switch_errors[(true_tag, pred_tag)] += 1

                # Position-based errors
                rel_pos = i / max(len(sent) - 1, 1)
                if rel_pos < 0.33:
                    position_errors["begin"] += 1
                elif rel_pos < 0.66:
                    position_errors["middle"] += 1
                else:
                    position_errors["end"] += 1
            else:
                tag_error_rate[true_tag]["correct"] += 1

            # Count positions
            rel_pos = i / max(len(sent) - 1, 1)
            if rel_pos < 0.33:
                total_by_position["begin"] += 1
            elif rel_pos < 0.66:
                total_by_position["middle"] += 1
            else:
                total_by_position["end"] += 1

    # Compile results
    results = {
        "top_confusion_pairs": confusion_pairs.most_common(15),
        "errors_at_switch_points": switch_errors.most_common(10),
        "errors_by_language": {
            lang: counts.most_common(5)
            for lang, counts in lang_errors.items()
        },
        "errors_by_position": {
            pos: {
                "errors": position_errors.get(pos, 0),
                "total": total_by_position.get(pos, 0),
                "error_rate": position_errors.get(pos, 0) / max(total_by_position.get(pos, 1), 1),
            }
            for pos in ["begin", "middle", "end"]
        },
        "per_tag_error_rate": {
            tag: {
                "accuracy": info["correct"] / max(info["total"], 1),
                "error_rate": 1 - info["correct"] / max(info["total"], 1),
                "total": info["total"],
            }
            for tag, info in sorted(tag_error_rate.items())
        },
    }

    if verbose:
        print(f"\n{'='*60}")
        print("Error Analysis")
        print(f"{'='*60}")

        print("\nTop 10 Confusion Pairs (True → Predicted):")
        for (true_tag, pred_tag), count in results["top_confusion_pairs"][:10]:
            print(f"  {true_tag:8s} → {pred_tag:8s}: {count:5d}")

        print("\nErrors at Code-Switching Points:")
        for (true_tag, pred_tag), count in results["errors_at_switch_points"][:5]:
            print(f"  {true_tag:8s} → {pred_tag:8s}: {count:5d}")

        print("\nError Rate by Position:")
        for pos, info in results["errors_by_position"].items():
            print(f"  {pos:8s}: {info['error_rate']:.4f} "
                  f"({info['errors']}/{info['total']})")

        print("\nPer-Tag Error Rates:")
        for tag, info in results["per_tag_error_rate"].items():
            bar = "█" * int(info["accuracy"] * 20)
            print(f"  {tag:8s}: {info['accuracy']:.4f} {bar}")

    if save_path:
        with open(save_path, "w") as f:
            # Convert tuples keys to strings for JSON serialization
            serializable = {
                "top_confusion_pairs": [
                    {"true": t, "pred": p, "count": c}
                    for (t, p), c in results["top_confusion_pairs"]
                ],
                "errors_at_switch_points": [
                    {"true": t, "pred": p, "count": c}
                    for (t, p), c in results["errors_at_switch_points"]
                ],
                "errors_by_position": results["errors_by_position"],
                "per_tag_error_rate": results["per_tag_error_rate"],
            }
            json.dump(serializable, f, indent=2)
        print(f"  Error analysis saved to {save_path}")

    return results


# ─── Model Comparison ─────────────────────────────────────────────────────────

def compare_models(results_dict: Dict[str, Dict],
                   save_path: str = None,
                   verbose: bool = True) -> str:
    """
    Create a comparison table of multiple models.
    
    Args:
        results_dict: {model_name: metrics_dict}
        save_path: Optional path to save comparison
        
    Returns:
        Formatted comparison table string
    """
    headers = ["Model", "Accuracy", "P (macro)", "R (macro)",
               "F1 (macro)", "F1 (weighted)"]
    rows = []

    for model_name, metrics in results_dict.items():
        rows.append([
            model_name,
            f"{metrics.get('accuracy', 0):.4f}",
            f"{metrics.get('precision_macro', 0):.4f}",
            f"{metrics.get('recall_macro', 0):.4f}",
            f"{metrics.get('f1_macro', 0):.4f}",
            f"{metrics.get('f1_weighted', 0):.4f}",
        ])

    # Sort by F1 weighted
    rows.sort(key=lambda x: float(x[5]), reverse=True)

    # Format table
    col_widths = [max(len(h), max(len(r[i]) for r in rows))
                  for i, h in enumerate(headers)]

    separator = "+" + "+".join("-" * (w + 2) for w in col_widths) + "+"
    header_row = "|" + "|".join(f" {h:^{w}s} " for h, w in zip(headers, col_widths)) + "|"

    table_lines = [separator, header_row, separator]
    for row in rows:
        row_str = "|" + "|".join(f" {v:^{w}s} " for v, w in zip(row, col_widths)) + "|"
        table_lines.append(row_str)
    table_lines.append(separator)

    table = "\n".join(table_lines)

    if verbose:
        print(f"\n{'='*60}")
        print("Model Comparison")
        print(f"{'='*60}")
        print(table)

    if save_path:
        with open(save_path, "w") as f:
            f.write(table + "\n\n")
            f.write(json.dumps(
                {k: {kk: round(vv, 4) if isinstance(vv, float) else vv
                     for kk, vv in v.items()}
                 for k, v in results_dict.items()},
                indent=2
            ))
        print(f"  Comparison saved to {save_path}")

    return table


# ─── Training Curve Plots ────────────────────────────────────────────────────

def plot_training_curves(history: Dict,
                         model_name: str = "Model",
                         save_path: str = None):
    """
    Plot training and validation loss/accuracy curves.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss curves
    axes[0].plot(epochs, history["train_loss"], "o-", label="Train Loss",
                 color="#e74c3c", linewidth=2, markersize=5)
    if "val_loss" in history:
        axes[0].plot(epochs, history["val_loss"], "s-", label="Val Loss",
                     color="#3498db", linewidth=2, markersize=5)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title(f"{model_name} — Loss Curves")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy curves
    if "train_accuracy" in history:
        axes[1].plot(epochs, history["train_accuracy"], "o-",
                     label="Train Accuracy", color="#e74c3c",
                     linewidth=2, markersize=5)
    if "val_accuracy" in history:
        axes[1].plot(epochs, history["val_accuracy"], "s-",
                     label="Val Accuracy", color="#3498db",
                     linewidth=2, markersize=5)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title(f"{model_name} — Accuracy Curves")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Training curves saved to {save_path}")

    plt.close(fig)


def plot_model_comparison_bar(results_dict: Dict[str, Dict],
                              save_path: str = None):
    """Plot bar chart comparing models on key metrics."""
    models = list(results_dict.keys())
    metrics = ["accuracy", "f1_macro", "f1_weighted"]
    metric_labels = ["Accuracy", "F1 (Macro)", "F1 (Weighted)"]

    x = np.arange(len(models))
    width = 0.25
    colors = ["#3498db", "#e74c3c", "#2ecc71"]

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, (metric, label, color) in enumerate(zip(metrics, metric_labels, colors)):
        values = [results_dict[m].get(metric, 0) for m in models]
        bars = ax.bar(x + i * width, values, width, label=label,
                      color=color, alpha=0.85, edgecolor="white")

        # Add value labels
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison — POS Tagging Performance")
    ax.set_xticks(x + width)
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.legend(loc="lower right")
    ax.set_ylim(0, 1.15)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Model comparison chart saved to {save_path}")

    plt.close(fig)
