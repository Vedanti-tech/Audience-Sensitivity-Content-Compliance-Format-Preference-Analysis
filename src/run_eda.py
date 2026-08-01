"""
run_eda.py
----------
Runs the full analytical methodology end-to-end and saves:
  - PNG charts for every analysis section into ../outputs/charts/
  - A markdown findings report into ../outputs/research_findings.md

This is the script behind the "Research paper (EDA, insights,
recommendations)" deliverable.

Run from inside src/:
    python run_eda.py --data ../data/france_top50_sample.csv
"""

import argparse
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless backend, no display needed
import matplotlib.pyplot as plt
import seaborn as sns

from data_prep import load_and_prepare
from kpis import compute_kpis

sns.set_theme(style="whitegrid")

CHART_DIR = "../outputs/charts"
REPORT_PATH = "../outputs/research_findings.md"


def save_fig(fig, name):
    os.makedirs(CHART_DIR, exist_ok=True)
    path = os.path.join(CHART_DIR, name)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return path


def explicit_content_analysis(df, report_lines):
    report_lines.append("## 1. Explicit Content Sensitivity Analysis\n")

    share = df["is_explicit"].value_counts(normalize=True) * 100
    fig, ax = plt.subplots(figsize=(5, 5))
    share.rename({True: "Explicit", False: "Clean"}).plot.pie(
        autopct="%.1f%%", ax=ax, colors=["#4C72B0", "#DD8452"]
    )
    ax.set_ylabel("")
    ax.set_title("Explicit vs Clean Content Share")
    save_fig(fig, "01_explicit_vs_clean_share.png")

    rank_dist = pd.crosstab(df["rank_tier"], df["is_explicit"], normalize="index") * 100
    fig, ax = plt.subplots(figsize=(6, 4))
    rank_dist.rename(columns={True: "Explicit", False: "Clean"}).plot.bar(
        stacked=True, ax=ax, color=["#DD8452", "#4C72B0"]
    )
    ax.set_ylabel("% of tracks")
    ax.set_title("Explicit Content Distribution by Rank Tier")
    save_fig(fig, "02_explicit_by_rank_tier.png")

    pop_compare = df.groupby("is_explicit")["popularity"].mean()
    report_lines.append(
        f"- Explicit tracks make up **{share.get(True, 0):.1f}%** of all chart "
        f"entries; clean tracks make up **{share.get(False, 0):.1f}%**.\n"
        f"- Average popularity — Explicit: **{pop_compare.get(True, 0):.1f}**, "
        f"Clean: **{pop_compare.get(False, 0):.1f}**.\n"
    )


def format_analysis(df, report_lines):
    report_lines.append("## 2. Release Format Preference Analysis\n")

    fmt_share = df["album_type"].value_counts(normalize=True) * 100
    fig, ax = plt.subplots(figsize=(5, 5))
    fmt_share.plot.pie(autopct="%.1f%%", ax=ax, colors=["#55A868", "#C44E52"])
    ax.set_ylabel("")
    ax.set_title("Single vs Album Track Representation")
    save_fig(fig, "03_format_share.png")

    fmt_by_rank = pd.crosstab(df["rank_tier"], df["album_type"], normalize="index") * 100
    fig, ax = plt.subplots(figsize=(6, 4))
    fmt_by_rank.plot.bar(stacked=True, ax=ax, color=["#C44E52", "#55A868"])
    ax.set_ylabel("% of tracks")
    ax.set_title("Format Mix by Rank Tier")
    save_fig(fig, "04_format_by_rank_tier.png")

    pop_by_fmt = df.groupby("album_type")["popularity"].mean()
    report_lines.append(
        f"- Singles: **{fmt_share.get('single', 0):.1f}%** of chart entries "
        f"(avg popularity {pop_by_fmt.get('single', 0):.1f}); "
        f"Albums: **{fmt_share.get('album', 0):.1f}%** "
        f"(avg popularity {pop_by_fmt.get('album', 0):.1f}).\n"
    )


def album_structure_analysis(df, report_lines):
    report_lines.append("## 3. Album Structure Impact Analysis\n")

    album_df = df[df["album_type"] == "album"]
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(album_df["total_tracks"], bins=15, ax=ax, color="#4C72B0")
    ax.set_title("Album Size (total_tracks) Distribution")
    save_fig(fig, "05_album_size_distribution.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.scatterplot(data=album_df, x="total_tracks", y="popularity", alpha=0.4, ax=ax)
    sns.regplot(data=album_df, x="total_tracks", y="popularity", scatter=False,
                ax=ax, color="red")
    ax.set_title("Album Size vs Track Popularity")
    save_fig(fig, "06_album_size_vs_popularity.png")

    corr = album_df[["total_tracks", "popularity"]].corr().iloc[0, 1]
    direction = "dilution (larger albums → lower avg popularity)" if corr < 0 \
        else "concentration (larger albums → higher avg popularity)"
    report_lines.append(
        f"- Correlation between album size and track popularity: **{corr:.3f}**, "
        f"suggesting a **{direction}** effect.\n"
    )


def duration_analysis(df, report_lines):
    report_lines.append("## 4. Song Duration Preference Analysis\n")

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(df["duration_min"], bins=25, ax=ax, color="#8172B2")
    ax.set_title("Song Duration Distribution (minutes)")
    save_fig(fig, "07_duration_distribution.png")

    bucket_dist = df["duration_bucket"].value_counts(normalize=True) * 100
    fig, ax = plt.subplots(figsize=(5, 5))
    bucket_dist.plot.pie(autopct="%.1f%%", ax=ax)
    ax.set_ylabel("")
    ax.set_title("Duration Buckets Share")
    save_fig(fig, "08_duration_buckets.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.scatterplot(data=df, x="duration_min", y="popularity", alpha=0.3, ax=ax)
    ax.set_title("Duration vs Popularity")
    save_fig(fig, "09_duration_vs_popularity.png")

    report_lines.append(
        f"- Median duration on the chart: **{df['duration_min'].median():.2f} min**.\n"
        f"- Bucket split: " +
        ", ".join(f"{k}: {v:.1f}%" for k, v in bucket_dist.items()) + "\n"
    )


def concentration_analysis(df, report_lines):
    report_lines.append("## 5. Content Attribute Concentration Analysis\n")

    rows = []
    for tier in ["Top 10", "Top 25", "Top 50"]:
        subset = df[df["position"] <= {"Top 10": 10, "Top 25": 25, "Top 50": 50}[tier]]
        rows.append({
            "Tier": tier,
            "Explicit %": round(subset["is_explicit"].mean() * 100, 1),
            "Single %": round((subset["album_type"] == "single").mean() * 100, 1),
            "Avg Duration (min)": round(subset["duration_min"].mean(), 2),
        })
    tier_df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(7, 4))
    tier_df.set_index("Tier")[["Explicit %", "Single %"]].plot.bar(ax=ax)
    ax.set_title("Content Attribute Density by Rank Tier")
    ax.set_ylabel("%")
    save_fig(fig, "10_attribute_density_by_tier.png")

    report_lines.append(tier_df.to_markdown(index=False) + "\n")
    return tier_df


def main(data_path):
    df = load_and_prepare(data_path)
    os.makedirs("../outputs", exist_ok=True)

    report_lines = []
    report_lines.append("# Research Findings — France Top 50 "
                         "Audience Sensitivity, Content Compliance & Format Analysis\n")
    report_lines.append(f"Dataset: {os.path.basename(data_path)} | "
                         f"Rows: {len(df)} | "
                         f"Date range: {df['date'].min().date()} to {df['date'].max().date()}\n")

    explicit_content_analysis(df, report_lines)
    format_analysis(df, report_lines)
    album_structure_analysis(df, report_lines)
    duration_analysis(df, report_lines)
    concentration_analysis(df, report_lines)

    report_lines.append("## Key Performance Indicators\n")
    kpis = compute_kpis(df)
    kpi_df = pd.DataFrame(list(kpis.items()), columns=["KPI", "Value"])
    report_lines.append(kpi_df.to_markdown(index=False) + "\n")

    report_lines.append("## Recommendations for Atlantic Recording Corporation\n")
    explicit_pct = df["is_explicit"].mean() * 100
    single_pct = (df["album_type"] == "single").mean() * 100
    report_lines.append(
        f"- With explicit content at **{explicit_pct:.1f}%** of chart entries, "
        f"weigh clean/radio edits for playlist-pitching where compliance risk matters.\n"
        f"- Singles represent **{single_pct:.1f}%** of chart tracks — favor "
        f"single-led release strategy for France over large simultaneous album drops.\n"
        f"- Align target track length with the dominant duration bucket identified above "
        f"when localizing global releases for the French market.\n"
    )

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print(f"Charts saved to: {os.path.abspath(CHART_DIR)}")
    print(f"Report saved to: {os.path.abspath(REPORT_PATH)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="../data/france_top50_sample.csv")
    args = parser.parse_args()
    main(args.data)
