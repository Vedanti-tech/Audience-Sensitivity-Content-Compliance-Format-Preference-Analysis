"""
app.py
------
Streamlit dashboard for the France Top 50 project.

Run with:
    streamlit run app.py

Modules:
    - Explicit vs clean content analysis
    - Album format distribution charts
    - Song duration histograms
    - Rank-tier content attribute comparison
    - Content compliance summary panel

User Capabilities:
    - Date range selector
    - Rank tier filter (Top 10 / 25 / 50)
    - Explicit content toggle
    - Album type filter
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from data_prep import load_and_prepare
from kpis import compute_kpis

st.set_page_config(
    page_title="France Top 50 — Content Compliance Dashboard",
    layout="wide",
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "Atlantic_France.csv")


@st.cache_data
def get_data(path):
    return load_and_prepare(path)


st.title("🇫🇷 France Top 50 — Audience Sensitivity & Content Compliance Dashboard")
st.caption("Atlantic Recording Corporation | Content-centric intelligence for the French music market")

# --- Load data (with upload override) ---
uploaded = st.sidebar.file_uploader("Upload your own dataset (optional CSV, same schema)", type="csv")
if uploaded is not None:
    tmp_path = "temp_uploaded.csv"
    with open(tmp_path, "wb") as f:
        f.write(uploaded.getbuffer())
    df = load_and_prepare(tmp_path)
else:
    if not os.path.exists(DATA_PATH):
        st.error(f"No dataset found at {DATA_PATH}. Run data/generate_sample_data.py first, "
                 f"or upload a CSV in the sidebar.")
        st.stop()
    df = get_data(DATA_PATH)

# ---------------- Sidebar Filters ----------------
st.sidebar.header("Filters")

min_date, max_date = df["date"].min(), df["date"].max()
date_range = st.sidebar.date_input(
    "Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date
)

rank_tier = st.sidebar.multiselect(
    "Rank tier", options=["Top 10", "Top 25", "Top 50"], default=["Top 10", "Top 25", "Top 50"]
)

explicit_filter = st.sidebar.radio(
    "Explicit content", options=["All", "Explicit only", "Clean only"], index=0
)

album_type_filter = st.sidebar.multiselect(
    "Album type", options=sorted(df["album_type"].unique()), default=list(df["album_type"].unique())
)

# ---------------- Apply filters ----------------
if isinstance(date_range, tuple) and len(date_range) == 2:
    start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    mask = (df["date"] >= start) & (df["date"] <= end)
else:
    mask = pd.Series(True, index=df.index)

filtered = df[mask]
filtered = filtered[filtered["rank_tier"].isin(rank_tier)]
filtered = filtered[filtered["album_type"].isin(album_type_filter)]

if explicit_filter == "Explicit only":
    filtered = filtered[filtered["is_explicit"]]
elif explicit_filter == "Clean only":
    filtered = filtered[~filtered["is_explicit"]]

if filtered.empty:
    st.warning("No data matches the current filters.")
    st.stop()

# ---------------- KPI summary panel ----------------
st.subheader("📊 Content Compliance Summary")
kpis = compute_kpis(filtered)
cols = st.columns(len(kpis) - 1)  # exclude "Total Rows Analyzed" from cards
kpi_items = [(k, v) for k, v in kpis.items() if k != "Total Rows Analyzed"]
for col, (k, v) in zip(cols, kpi_items):
    col.metric(k, v)
st.caption(f"Rows analyzed: {kpis['Total Rows Analyzed']}")

st.divider()

# ---------------- Explicit vs Clean ----------------
st.subheader("🔞 Explicit vs Clean Content Analysis")
c1, c2 = st.columns(2)
with c1:
    share = filtered["is_explicit"].value_counts().rename({True: "Explicit", False: "Clean"})
    fig = px.pie(values=share.values, names=share.index, title="Explicit vs Clean Share")
    st.plotly_chart(fig, use_container_width=True)
with c2:
    rank_dist = (
        filtered.groupby("rank_tier")["is_explicit"]
        .value_counts(normalize=True).mul(100).rename("pct").reset_index()
    )
    rank_dist["is_explicit"] = rank_dist["is_explicit"].map({True: "Explicit", False: "Clean"})
    fig = px.bar(rank_dist, x="rank_tier", y="pct", color="is_explicit",
                 title="Explicit Content by Rank Tier", barmode="stack",
                 category_orders={"rank_tier": ["Top 10", "Top 25", "Top 50"]})
    st.plotly_chart(fig, use_container_width=True)

# ---------------- Album Format ----------------
st.subheader("💿 Album Format Distribution")
c1, c2 = st.columns(2)
with c1:
    fmt = filtered["album_type"].value_counts()
    fig = px.pie(values=fmt.values, names=fmt.index, title="Single vs Album Share")
    st.plotly_chart(fig, use_container_width=True)
with c2:
    fig = px.box(filtered, x="album_type", y="popularity", title="Popularity by Album Type")
    st.plotly_chart(fig, use_container_width=True)

# ---------------- Duration ----------------
st.subheader("⏱️ Song Duration Analysis")
c1, c2 = st.columns(2)
with c1:
    fig = px.histogram(filtered, x="duration_min", nbins=30, title="Duration Distribution (min)")
    st.plotly_chart(fig, use_container_width=True)
with c2:
    fig = px.scatter(filtered, x="duration_min", y="popularity", color="album_type",
                      title="Duration vs Popularity", opacity=0.5)
    st.plotly_chart(fig, use_container_width=True)

# ---------------- Rank-tier attribute comparison ----------------
st.subheader("🏆 Rank-Tier Content Attribute Comparison")
tier_summary = (
    filtered.groupby("rank_tier")
    .agg(explicit_pct=("is_explicit", "mean"),
         single_pct=("album_type", lambda x: (x == "single").mean()),
         avg_duration=("duration_min", "mean"),
         avg_popularity=("popularity", "mean"))
    .reindex(["Top 10", "Top 25", "Top 50"])
    .dropna(how="all")
)
tier_summary["explicit_pct"] = (tier_summary["explicit_pct"] * 100).round(1)
tier_summary["single_pct"] = (tier_summary["single_pct"] * 100).round(1)
tier_summary["avg_duration"] = tier_summary["avg_duration"].round(2)
tier_summary["avg_popularity"] = tier_summary["avg_popularity"].round(1)
st.dataframe(tier_summary, use_container_width=True)

st.divider()
with st.expander("View raw filtered data"):
    st.dataframe(filtered, use_container_width=True)
