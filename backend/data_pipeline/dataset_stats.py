"""
Week 2 - Dataset statistics and charts for the Thursday meeting.

Answers three questions:
    1. What is in the dataset?   (counts by culture, material, period, department)
    2. Is the text rich enough for TF-IDF?   (words per description, vocabulary size)
    3. Can Method B work?   (do artifacts share culture/material/period with
                             enough others that metadata can change the ranking?)

Run:  python backend/data_pipeline/dataset_stats.py
Outputs: results/dataset_stats.txt and results/figures/*.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "artifacts.csv"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
META = ["culture", "material", "period"]

BAR = "#2a78d6"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"


def bar_chart(counts: pd.Series, title: str, filename: str, keep_order: bool = False) -> None:
    """Horizontal bar chart (biggest at the top unless keep_order), value at the bar's end."""
    if keep_order:
        counts = counts.iloc[::-1]
    else:  # sort by size, but keep the "All others" bucket at the bottom
        counts = counts.sort_values()
        is_rest = counts.index.str.startswith("All others")
        counts = pd.concat([counts[is_rest], counts[~is_rest]])
    fig, ax = plt.subplots(figsize=(7, 0.36 * len(counts) + 1.1), dpi=200)
    bars = ax.barh(counts.index, counts.values, color=BAR, height=0.62)
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_width() + counts.max() * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{value:,}", va="center", fontsize=9, color=MUTED)
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.tick_params(axis="y", colors=INK, labelsize=9, length=0)
    ax.tick_params(axis="x", colors=MUTED, labelsize=8)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(0, counts.max() * 1.12)
    fig.tight_layout()
    fig.savefig(FIGURES / filename)
    plt.close(fig)


def top_n(series: pd.Series, n: int = 12) -> pd.Series:
    """Keep the n biggest groups and add the rest up as 'Other (k more)'."""
    counts = series.value_counts()
    if len(counts) <= n:
        return counts
    rest = counts.iloc[n:]
    return pd.concat([counts.iloc[:n], pd.Series({f"All others ({len(rest)} groups)": rest.sum()})])


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA)
    words = df["description"].str.split().str.len()
    vocabulary = set(" ".join(df["text"]).lower().split())

    # Method B check: for each artifact, how many OTHER artifacts share k of the 3 fields?
    match_counts = {k: [] for k in (1, 2, 3)}
    for i, row in df.iterrows():
        matches = sum((df[col] == row[col]).astype(int) for col in META)
        matches = matches.drop(i)
        for k in (1, 2, 3):
            match_counts[k].append(int((matches >= k).sum()))
    has_2plus = sum(1 for c in match_counts[2] if c >= 5)

    lines = [
        "DATASET STATISTICS - Cleveland Museum of Art, 3-D artifacts",
        "=" * 60,
        f"Artifacts:                 {len(df):,}",
        f"Departments:               {df['department'].nunique()}",
        f"Cultures (after cleaning): {df['culture'].nunique()}",
        f"Materials:                 {df['material'].nunique()}",
        f"Period bands:              {df['period'].nunique()}",
        f"Object types:              {df['type'].nunique()}",
        f"Date range:                {df['year_start'].min()} to {df['year_end'].max()} (negative = BCE)",
        "",
        "Completeness (every field is filled for all records):",
        *[f"  {c:<12}{df[c].notna().mean():.0%}" for c in ["description", *META, "image_url"]],
        "",
        "Description length (words):",
        f"  mean {words.mean():.0f} | median {words.median():.0f} | min {words.min()} | max {words.max()}",
        f"  total words in all texts: {words.sum():,}",
        f"  distinct words (rough vocabulary, before TF-IDF cleaning): {len(vocabulary):,}",
        "",
        "Can Method B work?  For each artifact, how many OTHER artifacts share...",
        *[
            f"  at least {k} of 3 fields: median {pd.Series(match_counts[k]).median():.0f}, "
            f"min {min(match_counts[k])}"
            for k in (1, 2, 3)
        ],
        f"  artifacts with 5+ others sharing 2 or more fields: {has_2plus:,} of {len(df):,} "
        f"({has_2plus / len(df):.0%})",
        "",
        "Top cultures:", *[f"  {k:<28}{v:>5}" for k, v in df["culture"].value_counts().head(10).items()],
        "",
        "Materials:", *[f"  {k:<28}{v:>5}" for k, v in df["material"].value_counts().items()],
        "",
        "Period bands:", *[f"  {k:<28}{v:>5}" for k, v in df["period"].value_counts().items()],
    ]
    report = "\n".join(lines)
    (RESULTS / "dataset_stats.txt").write_text(report, encoding="utf-8")
    print(report)

    bar_chart(top_n(df["culture"]), "Artifacts by culture (top 12)", "by_culture.png")
    bar_chart(top_n(df["material"]), "Artifacts by main material", "by_material.png")
    order = ["Before 1000 BCE", "1000 BCE – 1 CE", "1 – 500 CE", "500 – 1000", "1000 – 1400",
             "1400 – 1600", "1600 – 1800", "1800 – 1900", "1900 and later"]
    period_counts = df["period"].value_counts().reindex(order).dropna().astype(int)
    bar_chart(period_counts, "Artifacts by period (oldest at the top)", "by_period.png", keep_order=True)
    bar_chart(df["department"].value_counts(), "Artifacts by museum department", "by_department.png")

    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=200)
    ax.hist(words, bins=40, color=BAR, edgecolor="white", linewidth=0.6)
    ax.set_title("Words per description", loc="left", fontsize=12, color=INK, pad=10)
    ax.set_xlabel("words", color=MUTED, fontsize=9)
    ax.set_ylabel("artifacts", color=MUTED, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIGURES / "description_length.png")
    plt.close(fig)
    print(f"\nCharts saved in {FIGURES.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
