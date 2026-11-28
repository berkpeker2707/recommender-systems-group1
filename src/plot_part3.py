"""
The Part 3 figure: the accuracy-diversity frontier of MMR on item-kNN.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.plot_part2 import MODEL_STYLE, _clean_axes

# the base model is item-kNN, so the figure keeps its Part 2 color and marker
COLOR, MARKER, _ = MODEL_STYLE["Item-based kNN"]


def plot_frontier(tradeoff_table, path: Path):
    """Left: NDCG@10 against intra-list diversity, one point per lambda. Right: coverage and Gini."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # coverage and Gini have very different ranges, so each gets its own small panel
    fig, axes = plt.subplot_mosaic(
        [["frontier", "coverage"], ["frontier", "gini"]], figsize=(10, 4.4), width_ratios=[1.5, 1]
    )
    rows = tradeoff_table.sort_values("lambda", ascending=False)

    ax = axes["frontier"]
    ax.errorbar(
        rows["Intra-list diversity"],
        rows["NDCG@10"],
        yerr=rows["ndcg_ci"],
        color=COLOR,
        ecolor="#f3b79f",
        marker=MARKER,
        markersize=5,
        linewidth=2,
        elinewidth=1,
        capsize=2,
    )
    for lam, diversity, ndcg in zip(rows["lambda"], rows["Intra-list diversity"], rows["NDCG@10"]):
        ax.annotate(
            f"λ={lam}",
            (diversity, ndcg),
            xytext=(-5, -4),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=7,
            color="#333333",
        )
    ax.set_xlabel(
        "intra-list diversity\n(mean genre Jaccard distance over the 45 pairs of a top-10)"
    )
    ax.set_ylabel("test NDCG@10")
    # room on the left for the label of the first point
    ax.margins(x=0.1)
    ax.set_title(
        "Accuracy-diversity frontier: MMR on item-kNN\n"
        "(λ=1.0 is the plain item-kNN ranking; bars = 95% CI over test users)",
        fontsize=10,
    )
    _clean_axes(ax)

    panels = [
        (
            "coverage",
            "Catalogue coverage",
            "Catalogue coverage\n(share of all movies in at least one list)",
        ),
        (
            "gini",
            "Gini",
            "Gini of how often each movie is recommended\n(0 = all equal, 1 = one movie)",
        ),
    ]
    for name, column, title in panels:
        ax = axes[name]
        ax.plot(rows["lambda"], rows[column], color=COLOR, marker=MARKER, markersize=4, linewidth=2)
        ax.set_title(title, fontsize=9)
        # lambda runs from 1 down to 0, so more diversity is to the right, as in the left panel
        ax.set_xlim(1.05, -0.05)
        _clean_axes(ax)
    axes["coverage"].tick_params(labelbottom=False)
    axes["gini"].set_xlabel("MMR trade-off λ\n(1 = plain item-kNN, 0 = diversity only)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
