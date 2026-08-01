"""
kpis.py
-------
Computes the 5 Key Performance Indicators defined in the project brief.

All boolean filtering here uses .to_numpy() comparisons instead of
plain pandas Series comparisons. This sidesteps a class of pandas
version-dependent bugs where nullable/extension dtypes (introduced in
some pandas versions for text columns) can produce NA-containing
boolean masks that pandas' .loc/[] indexing refuses to use. Numpy
array comparisons always return a plain boolean array, so this is
safe on any pandas version.
"""

import numpy as np
import pandas as pd


def compute_kpis(df: pd.DataFrame) -> dict:
    df = df.copy()

    # Defensive: guarantee clean, plain values with no NA, converted
    # to numpy arrays up front for every column used in a comparison.
    is_explicit = np.asarray(df["is_explicit"].fillna(False), dtype=bool)
    album_type = df["album_type"].fillna("unknown").to_numpy(dtype=object)
    rank_tier = df["rank_tier"].fillna("unknown").to_numpy(dtype=object)

    total = len(df)

    explicit_share = round(is_explicit.mean() * 100, 2)
    clean_dominance_ratio = round(
        (1 - is_explicit.mean()) / max(is_explicit.mean(), 1e-9), 2
    )

    single_count = int((album_type == "single").sum())
    album_count = int((album_type == "album").sum())
    single_vs_album_ratio = round(single_count / max(album_count, 1), 2)

    avg_duration_min = round(df["duration_min"].mean(), 2)

    # Album Size Impact Index: correlation between total_tracks and popularity
    album_mask = album_type == "album"
    if album_mask.sum() > 1:
        album_size_impact_index = round(
            df.loc[album_mask, ["total_tracks", "popularity"]].corr().iloc[0, 1], 3
        )
    else:
        album_size_impact_index = 0.0

    # Content Acceptance Score: avg popularity of explicit tracks in Top 10
    top10_mask = rank_tier == "Top 10"
    explicit_top10_mask = top10_mask & is_explicit
    if explicit_top10_mask.sum() > 0:
        content_acceptance_score = round(
            df.loc[explicit_top10_mask, "popularity"].mean(), 2
        )
    else:
        content_acceptance_score = 0.0

    return {
        "Explicit Content Share (%)": explicit_share,
        "Clean Content Dominance Ratio": clean_dominance_ratio,
        "Single vs Album Track Ratio": single_vs_album_ratio,
        "Average Song Duration (min)": avg_duration_min,
        "Album Size Impact Index (corr w/ popularity)": album_size_impact_index,
        "Content Acceptance Score (avg popularity, explicit, Top10)": content_acceptance_score,
        "Total Rows Analyzed": total,
    }


if __name__ == "__main__":
    from data_prep import load_and_prepare
    df = load_and_prepare("../data/france_top50_sample.csv")
    kpis = compute_kpis(df)
    for k, v in kpis.items():
        print(f"{k}: {v}")
