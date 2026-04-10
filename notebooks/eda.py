"""
Exploratory Data Analysis (EDA)
================================
Comprehensive analysis and visualization of the code-mixed
POS tagging dataset. Generates publication-quality plots.

Usage:
    python notebooks/eda.py
"""

import os
import sys
import json
from collections import Counter, defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.preprocessing import load_all_splits, compute_dataset_stats


# ─── Plot Styling ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.figsize": (12, 7),
    "font.size": 12,
    "font.family": "sans-serif",
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.dpi": 150,
})
sns.set_style("whitegrid")
sns.set_palette("husl")

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def display_samples(sentences, n=5):
    """Display sample sentences with their annotations."""
    print("\n" + "=" * 70)
    print("SAMPLE SENTENCES")
    print("=" * 70)

    for idx, sent in enumerate(sentences[:n]):
        print(f"\n── Sentence {idx + 1} ({'  '.join([t[0] for t in sent])}) ──")
        print(f"  {'Token':20s} {'Language':8s} {'POS Tag':8s}")
        print(f"  {'-'*38}")
        for token, lang, pos in sent:
            print(f"  {token:20s} {lang:8s} {pos:8s}")


def plot_tag_distribution(sentences, save_path=None):
    """Plot POS tag frequency distribution."""
    tag_counts = Counter()
    for sent in sentences:
        for _, _, pos in sent:
            tag_counts[pos] += 1

    tags = [t for t, _ in tag_counts.most_common()]
    counts = [c for _, c in tag_counts.most_common()]
    total = sum(counts)
    percentages = [c / total * 100 for c in counts]

    fig, ax = plt.subplots(figsize=(14, 6))
    colors = sns.color_palette("husl", len(tags))
    bars = ax.bar(tags, counts, color=colors, edgecolor="white", linewidth=0.8)

    # Add count and percentage labels
    for bar, count, pct in zip(bars, counts, percentages):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(counts) * 0.01,
                f"{count}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=9)

    ax.set_xlabel("POS Tag")
    ax.set_ylabel("Frequency")
    ax.set_title("POS Tag Distribution in Code-Mixed Dataset")
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
        print(f"  Saved: {save_path}")
    plt.close(fig)


def plot_sentence_length_distribution(sentences, save_path=None):
    """Plot sentence length histogram."""
    lengths = [len(sent) for sent in sentences]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram
    axes[0].hist(lengths, bins=30, color="#3498db", edgecolor="white",
                 alpha=0.85, density=False)
    axes[0].axvline(np.mean(lengths), color="#e74c3c", linestyle="--",
                    linewidth=2, label=f"Mean: {np.mean(lengths):.1f}")
    axes[0].axvline(np.median(lengths), color="#2ecc71", linestyle="--",
                    linewidth=2, label=f"Median: {np.median(lengths):.1f}")
    axes[0].set_xlabel("Sentence Length (tokens)")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Sentence Length Distribution")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Box plot
    bp = axes[1].boxplot(lengths, vert=True, patch_artist=True,
                         boxprops=dict(facecolor="#3498db", alpha=0.7),
                         medianprops=dict(color="#e74c3c", linewidth=2))
    axes[1].set_ylabel("Length (tokens)")
    axes[1].set_title("Sentence Length Box Plot")
    axes[1].grid(True, alpha=0.3)

    # Add stats text
    stats_text = (f"N = {len(lengths)}\n"
                  f"Mean = {np.mean(lengths):.1f}\n"
                  f"Std = {np.std(lengths):.1f}\n"
                  f"Min = {min(lengths)}\n"
                  f"Max = {max(lengths)}")
    axes[1].text(1.3, np.median(lengths), stats_text, fontsize=10,
                 verticalalignment="center",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow"))

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
        print(f"  Saved: {save_path}")
    plt.close(fig)


def plot_language_distribution(sentences, save_path=None):
    """Plot language tag distribution."""
    lang_counts = Counter()
    for sent in sentences:
        for _, lang, _ in sent:
            lang_counts[lang] += 1

    labels = list(lang_counts.keys())
    sizes = list(lang_counts.values())
    total = sum(sizes)
    colors = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12", "#9b59b6"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Pie chart
    wedges, texts, autotexts = axes[0].pie(
        sizes, labels=labels, autopct="%1.1f%%",
        colors=colors[:len(labels)], startangle=90,
        textprops={"fontsize": 12},
        wedgeprops={"edgecolor": "white", "linewidth": 2},
    )
    axes[0].set_title("Language Distribution (Tokens)")

    # Bar chart
    bars = axes[1].bar(labels, sizes, color=colors[:len(labels)],
                       edgecolor="white", linewidth=0.8)
    for bar, count in zip(bars, sizes):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + total * 0.005,
                     f"{count:,}\n({count/total*100:.1f}%)",
                     ha="center", va="bottom", fontsize=10)
    axes[1].set_xlabel("Language")
    axes[1].set_ylabel("Token Count")
    axes[1].set_title("Language Distribution (Bar)")
    axes[1].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
        print(f"  Saved: {save_path}")
    plt.close(fig)


def compute_code_mixing_index(sentences):
    """
    Compute the Code-Mixing Index (CMI).
    
    CMI = (N - max(Li)) / N * 100, where:
    - N = total tokens (excluding universal/punctuation)
    - max(Li) = frequency of the dominant language
    """
    cmis = []
    for sent in sentences:
        lang_counts = Counter()
        for _, lang, _ in sent:
            if lang not in ("univ", "unk"):
                lang_counts[lang] += 1

        N = sum(lang_counts.values())
        if N > 0 and len(lang_counts) > 1:
            max_lang = max(lang_counts.values())
            cmi = (N - max_lang) / N * 100
            cmis.append(cmi)
        elif N > 0:
            cmis.append(0.0)

    return cmis


def plot_code_mixing_analysis(sentences, save_path=None):
    """Analyze and plot code-mixing patterns."""
    cmis = compute_code_mixing_index(sentences)

    # Count switch points per sentence
    switch_counts = []
    for sent in sentences:
        switches = 0
        for i in range(1, len(sent)):
            prev_lang = sent[i-1][1]
            curr_lang = sent[i][1]
            if (prev_lang != curr_lang and
                prev_lang not in ("univ", "unk") and
                curr_lang not in ("univ", "unk")):
                switches += 1
        switch_counts.append(switches)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # CMI Distribution
    axes[0, 0].hist(cmis, bins=20, color="#3498db", edgecolor="white", alpha=0.85)
    axes[0, 0].axvline(np.mean(cmis), color="#e74c3c", linestyle="--",
                       label=f"Mean CMI: {np.mean(cmis):.1f}%")
    axes[0, 0].set_xlabel("Code-Mixing Index (%)")
    axes[0, 0].set_ylabel("Count")
    axes[0, 0].set_title("Code-Mixing Index Distribution")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Switch points distribution
    switch_counter = Counter(switch_counts)
    x_vals = sorted(switch_counter.keys())
    y_vals = [switch_counter[x] for x in x_vals]
    axes[0, 1].bar(x_vals, y_vals, color="#e74c3c", edgecolor="white", alpha=0.85)
    axes[0, 1].set_xlabel("Number of Language Switches")
    axes[0, 1].set_ylabel("Sentence Count")
    axes[0, 1].set_title("Language Switch Points per Sentence")
    axes[0, 1].grid(True, alpha=0.3)

    # CMI vs Sentence Length
    lengths = [len(sent) for sent in sentences]
    axes[1, 0].scatter(lengths[:len(cmis)], cmis, alpha=0.3, s=15, color="#2ecc71")
    axes[1, 0].set_xlabel("Sentence Length")
    axes[1, 0].set_ylabel("CMI (%)")
    axes[1, 0].set_title("CMI vs Sentence Length")
    axes[1, 0].grid(True, alpha=0.3)

    # POS tags at switch points
    switch_tags = Counter()
    for sent in sentences:
        for i in range(1, len(sent)):
            prev_lang = sent[i-1][1]
            curr_lang = sent[i][1]
            if (prev_lang != curr_lang and
                prev_lang not in ("univ", "unk") and
                curr_lang not in ("univ", "unk")):
                switch_tags[sent[i][2]] += 1

    if switch_tags:
        tags = [t for t, _ in switch_tags.most_common(10)]
        counts = [c for _, c in switch_tags.most_common(10)]
        axes[1, 1].barh(tags, counts, color="#f39c12", edgecolor="white", alpha=0.85)
        axes[1, 1].set_xlabel("Count")
        axes[1, 1].set_ylabel("POS Tag")
        axes[1, 1].set_title("POS Tags at Code-Switch Points")
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].invert_yaxis()

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
        print(f"  Saved: {save_path}")
    plt.close(fig)


def plot_tag_language_heatmap(sentences, save_path=None):
    """Plot heatmap of POS tag × Language distribution."""
    tag_lang = defaultdict(Counter)
    for sent in sentences:
        for _, lang, pos in sent:
            tag_lang[pos][lang] += 1

    tags = sorted(tag_lang.keys())
    langs = sorted(set(lang for counts in tag_lang.values() for lang in counts))

    matrix = np.zeros((len(tags), len(langs)))
    for i, tag in enumerate(tags):
        for j, lang in enumerate(langs):
            matrix[i, j] = tag_lang[tag].get(lang, 0)

    # Normalize per row (per tag)
    row_sums = matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    matrix_norm = matrix / row_sums

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        matrix_norm, annot=True, fmt=".2f",
        xticklabels=langs, yticklabels=tags,
        cmap="YlOrRd", ax=ax, linewidths=0.5,
        cbar_kws={"label": "Proportion"},
    )
    ax.set_xlabel("Language")
    ax.set_ylabel("POS Tag")
    ax.set_title("POS Tag × Language Distribution (Normalized)")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path)
        print(f"  Saved: {save_path}")
    plt.close(fig)


def plot_token_frequency(sentences, top_n=30, save_path=None):
    """Plot most frequent tokens."""
    token_counts = Counter()
    for sent in sentences:
        for token, _, _ in sent:
            token_counts[token.lower()] += 1

    tokens = [t for t, _ in token_counts.most_common(top_n)]
    counts = [c for _, c in token_counts.most_common(top_n)]

    fig, ax = plt.subplots(figsize=(14, 6))
    colors = sns.color_palette("viridis", len(tokens))
    ax.barh(list(reversed(tokens)), list(reversed(counts)),
            color=list(reversed(colors)), edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Frequency")
    ax.set_ylabel("Token")
    ax.set_title(f"Top {top_n} Most Frequent Tokens")
    ax.grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
        print(f"  Saved: {save_path}")
    plt.close(fig)


def plot_split_comparison(splits, save_path=None):
    """Compare train/val/test split statistics."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    split_names = list(splits.keys())
    colors = ["#3498db", "#e74c3c", "#2ecc71"]

    # Sentence counts
    counts = [len(splits[s]) for s in split_names]
    axes[0].bar(split_names, counts, color=colors, edgecolor="white")
    for i, (name, count) in enumerate(zip(split_names, counts)):
        axes[0].text(i, count + max(counts) * 0.02, str(count),
                     ha="center", fontsize=11, fontweight="bold")
    axes[0].set_title("Sentences per Split")
    axes[0].set_ylabel("Count")
    axes[0].grid(True, axis="y", alpha=0.3)

    # Token counts
    token_counts = [sum(len(s) for s in splits[sp]) for sp in split_names]
    axes[1].bar(split_names, token_counts, color=colors, edgecolor="white")
    for i, (name, count) in enumerate(zip(split_names, token_counts)):
        axes[1].text(i, count + max(token_counts) * 0.02, f"{count:,}",
                     ha="center", fontsize=11, fontweight="bold")
    axes[1].set_title("Tokens per Split")
    axes[1].set_ylabel("Count")
    axes[1].grid(True, axis="y", alpha=0.3)

    # Avg sentence length
    avg_lens = [np.mean([len(s) for s in splits[sp]]) for sp in split_names]
    axes[2].bar(split_names, avg_lens, color=colors, edgecolor="white")
    for i, (name, avg) in enumerate(zip(split_names, avg_lens)):
        axes[2].text(i, avg + max(avg_lens) * 0.02, f"{avg:.1f}",
                     ha="center", fontsize=11, fontweight="bold")
    axes[2].set_title("Avg Sentence Length")
    axes[2].set_ylabel("Tokens")
    axes[2].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
        print(f"  Saved: {save_path}")
    plt.close(fig)


# ─── Main EDA Pipeline ───────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("EXPLORATORY DATA ANALYSIS — Code-Mixed POS Tagging Dataset")
    print("=" * 70)

    data_dir = os.path.join(PROJECT_ROOT, "data")
    splits = load_all_splits(data_dir)

    if not splits:
        print("No data found. Run data/generate_dataset.py first.")
        return

    # Combine all splits for overall analysis
    all_sentences = []
    for split_sents in splits.values():
        all_sentences.extend(split_sents)

    train_sents = splits.get("train", [])

    # ── 1. Display Samples ──
    display_samples(train_sents, n=5)

    # ── 2. Dataset Statistics ──
    print("\n" + "=" * 70)
    print("DATASET STATISTICS")
    print("=" * 70)
    for name, sents in splits.items():
        stats = compute_dataset_stats(sents)
        print(f"\n{name.upper()}:")
        print(f"  Sentences:    {stats['num_sentences']:,}")
        print(f"  Tokens:       {stats['num_tokens']:,}")
        print(f"  Vocab size:   {stats['vocab_size']:,}")
        print(f"  Avg length:   {stats['avg_length']:.1f} ± {stats['std_length']:.1f}")
        print(f"  Length range:  [{stats['min_length']}, {stats['max_length']}]")
        print(f"  Tag dist:     {stats['tag_distribution']}")
        print(f"  Lang dist:    {stats['language_distribution']}")

    # ── 3. Visualizations ──
    print("\n" + "=" * 70)
    print("GENERATING VISUALIZATIONS")
    print("=" * 70)

    plot_tag_distribution(
        all_sentences,
        save_path=os.path.join(RESULTS_DIR, "eda_tag_distribution.png"),
    )

    plot_sentence_length_distribution(
        all_sentences,
        save_path=os.path.join(RESULTS_DIR, "eda_sentence_lengths.png"),
    )

    plot_language_distribution(
        all_sentences,
        save_path=os.path.join(RESULTS_DIR, "eda_language_distribution.png"),
    )

    plot_code_mixing_analysis(
        all_sentences,
        save_path=os.path.join(RESULTS_DIR, "eda_code_mixing.png"),
    )

    plot_tag_language_heatmap(
        all_sentences,
        save_path=os.path.join(RESULTS_DIR, "eda_tag_language_heatmap.png"),
    )

    plot_token_frequency(
        all_sentences, top_n=30,
        save_path=os.path.join(RESULTS_DIR, "eda_token_frequency.png"),
    )

    plot_split_comparison(
        splits,
        save_path=os.path.join(RESULTS_DIR, "eda_split_comparison.png"),
    )

    # ── 4. Code-Mixing Statistics ──
    cmis = compute_code_mixing_index(all_sentences)
    print(f"\n── Code-Mixing Index (CMI) ──")
    print(f"  Mean CMI:   {np.mean(cmis):.2f}%")
    print(f"  Median CMI: {np.median(cmis):.2f}%")
    print(f"  Std CMI:    {np.std(cmis):.2f}%")
    print(f"  Min CMI:    {np.min(cmis):.2f}%")
    print(f"  Max CMI:    {np.max(cmis):.2f}%")

    # Save EDA summary
    eda_summary = {
        "total_sentences": len(all_sentences),
        "total_tokens": sum(len(s) for s in all_sentences),
        "splits": {name: compute_dataset_stats(sents) for name, sents in splits.items()},
        "code_mixing_index": {
            "mean": round(np.mean(cmis), 2),
            "median": round(np.median(cmis), 2),
            "std": round(np.std(cmis), 2),
        },
    }
    with open(os.path.join(RESULTS_DIR, "eda_summary.json"), "w") as f:
        json.dump(eda_summary, f, indent=2)

    print(f"\n✅ EDA complete! All plots saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
