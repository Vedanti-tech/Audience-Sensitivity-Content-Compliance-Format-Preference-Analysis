"""
data_prep.py
------------
Step 1 of the methodology: Data Validation & Preparation

- Ensures 50 entries per day
- Converts duration from ms -> minutes
- Standardizes album_type labels
- Validates is_explicit flag consistency (same song shouldn't flip
  explicit status across days)
"""

import pandas as pd


def load_and_prepare(csv_path: str) -> pd.DataFrame:
    # Force plain object dtype at parse time — the earliest possible
    # control point. Prevents pandas versions that default to a
    # nullable "string" dtype from ever entering the pipeline.
    text_cols = ["song", "artist", "album_type", "album_cover_url"]
    df = pd.read_csv(csv_path, dtype={c: object for c in text_cols})

    # --- Drop fully duplicate rows (same snapshot logged twice) ---
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    n_dupes = n_before - len(df)
    if n_dupes > 0:
        print(f"[WARNING] Removed {n_dupes} fully duplicate row(s).")

    # --- Drop rows missing critical identifying fields ---
    critical_cols = ["date", "position", "song", "artist"]
    n_before = len(df)
    df = df.dropna(subset=critical_cols).reset_index(drop=True)
    n_missing = n_before - len(df)
    if n_missing > 0:
        print(f"[WARNING] Removed {n_missing} row(s) with missing "
              f"date/position/song/artist.")

    # --- Basic type fixes ---
    df["date"] = pd.to_datetime(df["date"], dayfirst=True)
    df["position"] = df["position"].astype(int)
    df["popularity"] = df["popularity"].astype(int)
    df["duration_ms"] = df["duration_ms"].astype(int)
    df["total_tracks"] = df["total_tracks"].astype(int)

    # is_explicit can arrive as bool, "True"/"False" strings, or 1/0
    df["is_explicit"] = df["is_explicit"].astype(str).str.strip().str.lower()
    df["is_explicit"] = df["is_explicit"].map({
        "true": True, "1": True, "yes": True,
        "false": False, "0": False, "no": False
    })

    # --- Standardize album_type labels ---
    df["album_type"] = df["album_type"].astype(str).str.strip().str.lower()
    df["album_type"] = df["album_type"].replace({
        "singles": "single", "albums": "album", "compilation": "album"
    })

    # --- Duration: ms -> minutes ---
    df["duration_min"] = (df["duration_ms"] / 60000).round(2)

    # --- Duration buckets ---
    def bucket_duration(m):
        if m < 2.5:
            return "short (<2.5min)"
        elif m <= 4:
            return "medium (2.5-4min)"
        else:
            return "long (>4min)"
    df["duration_bucket"] = df["duration_min"].apply(bucket_duration)

    # --- Validation: 50 entries per day ---
    daily_counts = df.groupby("date").size()
    incomplete_days = daily_counts[daily_counts != 50]
    if len(incomplete_days) > 0:
        print("[WARNING] These dates do not have exactly 50 entries:")
        print(incomplete_days)

    # --- Validation: explicit flag consistency per song+artist ---
    consistency = df.groupby(["song", "artist"])["is_explicit"].nunique()
    inconsistent = consistency[consistency > 1]
    if len(inconsistent) > 0:
        print(f"[WARNING] {len(inconsistent)} song(s) have inconsistent "
              f"is_explicit flags across days. Keeping most frequent value.")
        # Resolve by mode (most frequent flag per song), via a safe merge
        # (avoids silent NaNs from index-alignment edge cases)
        mode_map = (
            df.groupby(["song", "artist"])["is_explicit"]
            .agg(lambda x: x.value_counts().idxmax())
            .rename("is_explicit_resolved")
            .reset_index()
        )
        df = df.drop(columns=["is_explicit"]).merge(
            mode_map, on=["song", "artist"], how="left"
        )
        df = df.rename(columns={"is_explicit_resolved": "is_explicit"})

    # --- Final safety net: guarantee is_explicit is a clean boolean,
    # never NaN, regardless of upstream data quirks ---
    n_before = len(df)
    df = df.dropna(subset=["is_explicit"]).reset_index(drop=True)
    if len(df) < n_before:
        print(f"[WARNING] Removed {n_before - len(df)} row(s) with unresolved "
              f"is_explicit values.")
    df["is_explicit"] = df["is_explicit"].astype(bool)

    # --- Rank tier column (useful for later filters/analysis) ---
    def rank_tier(pos):
        if pos <= 10:
            return "Top 10"
        elif pos <= 25:
            return "Top 25"
        else:
            return "Top 50"
    df["rank_tier"] = df["position"].apply(rank_tier)

    df = df.sort_values(["date", "position"]).reset_index(drop=True)

    # --- Final dtype safety net for every text/category column ---
    for col in ["song", "artist", "album_type", "album_cover_url",
                "duration_bucket", "rank_tier"]:
        if col in df.columns:
            df[col] = df[col].astype(object)

    return df


if __name__ == "__main__":
    df = load_and_prepare("../data/france_top50_sample.csv")
    print(df.info())
    print(df.head())
