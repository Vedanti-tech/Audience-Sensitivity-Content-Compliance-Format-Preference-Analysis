"""
generate_sample_data.py
------------------------
Creates a SYNTHETIC France Top 50 daily playlist dataset that matches
the exact schema described in the project brief:

    date, position, song, artist, popularity, duration_ms,
    album_type, total_tracks, is_explicit, album_cover_url

Use this ONLY to test the pipeline end-to-end before you plug in your
real Atlantic API / Spotify-derived dataset. Once you have the real
data, just point the analysis scripts / Streamlit app at your real
CSV (same column names) and delete/ignore this generator.

Run:
    python generate_sample_data.py
Output:
    france_top50_sample.csv  (in this same folder)
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)

N_DAYS = 60          # 60 days of daily snapshots
N_POS = 50           # Top 50 positions per day

artists_pool = [
    "Aya Nakamura", "Jul", "Ninho", "SDM", "Gazo", "Tiakola", "Werenoi",
    "Ronisia", "Slimane", "Vitaa", "Angele", "Stromae", "Grand Corps Malade",
    "Damso", "Josman", "Zola", "Naps", "PLK", "Leto", "Freeze Corleone"
]

song_name_parts_1 = ["Nuit", "Coeur", "Rue", "Amour", "Silence", "Or", "Feu",
                      "Vie", "Ombre", "Ciel", "Lumiere", "Paris", "Reve", "Or Noir"]
song_name_parts_2 = ["Eternel", "Perdu", "Sauvage", "Doux", "Fatal", "Libre",
                      "Secret", "Fragile", "Intense", "Royal"]


def make_song_title():
    return f"{np.random.choice(song_name_parts_1)} {np.random.choice(song_name_parts_2)}"


rows = []
start_date = datetime(2026, 5, 1)

# Pre-generate a stable catalog of ~120 tracks so the same songs can
# recur across days (like a real chart), each with fixed attributes.
catalog_size = 120
catalog = []
for i in range(catalog_size):
    album_type = np.random.choice(["single", "album"], p=[0.55, 0.45])
    total_tracks = 1 if album_type == "single" else int(np.random.randint(6, 18))
    is_explicit = np.random.choice([True, False], p=[0.4, 0.6])
    duration_ms = int(np.random.normal(200000, 35000))
    duration_ms = max(90000, min(duration_ms, 340000))
    base_popularity = np.random.randint(40, 100)
    catalog.append({
        "song": make_song_title(),
        "artist": np.random.choice(artists_pool),
        "album_type": album_type,
        "total_tracks": total_tracks,
        "is_explicit": is_explicit,
        "duration_ms": duration_ms,
        "base_popularity": base_popularity,
        "album_cover_url": f"https://example.com/covers/track_{i}.jpg"
    })

for d in range(N_DAYS):
    current_date = start_date + timedelta(days=d)
    # Pick 50 tracks for today's chart (with replacement bias toward
    # higher base_popularity, mimicking chart persistence)
    weights = np.array([c["base_popularity"] for c in catalog], dtype=float)
    weights = weights / weights.sum()
    todays_indices = np.random.choice(
        len(catalog), size=N_POS, replace=False, p=weights
    )
    # Sort today's picks by a jittered popularity to assign ranks
    todays_tracks = [catalog[i] for i in todays_indices]
    jittered = [t["base_popularity"] + np.random.normal(0, 5) for t in todays_tracks]
    order = np.argsort(jittered)[::-1]  # descending popularity -> rank 1..50

    for rank, idx in enumerate(order, start=1):
        t = todays_tracks[idx]
        pop_score = int(np.clip(t["base_popularity"] + np.random.normal(0, 4), 1, 100))
        rows.append({
            "date": current_date.strftime("%Y-%m-%d"),
            "position": rank,
            "song": t["song"],
            "artist": t["artist"],
            "popularity": pop_score,
            "duration_ms": t["duration_ms"],
            "album_type": t["album_type"],
            "total_tracks": t["total_tracks"],
            "is_explicit": t["is_explicit"],
            "album_cover_url": t["album_cover_url"],
        })

df = pd.DataFrame(rows)
out_path = "france_top50_sample.csv"
df.to_csv(out_path, index=False)
print(f"Sample dataset generated: {out_path}")
print(f"Rows: {len(df)}  |  Days: {N_DAYS}  |  Positions/day: {N_POS}")
print(df.head())
