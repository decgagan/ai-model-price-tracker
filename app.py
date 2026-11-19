"""Small Streamlit app for exploring the price snapshots.

Run:  streamlit run app.py
"""
import sys
from pathlib import Path

import polars as pl
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
import analysis  # noqa: E402

st.set_page_config(page_title="AI model price tracker", layout="wide")
st.title("AI model price tracker")

df = analysis.comparable(analysis.load())
dates = sorted(df["snapshot_date"].unique().to_list())
st.caption(
    f"{len(dates)} weekly snapshot(s) from OpenRouter, latest {dates[-1]}. "
    "Open-weight is a heuristic: the model has a Hugging Face id."
)

date = st.sidebar.selectbox("Snapshot", dates[::-1])
weights = st.sidebar.multiselect("Weights", list(analysis.COLOURS), default=list(analysis.COLOURS))
providers = sorted(df["provider"].unique().to_list())
chosen = st.sidebar.multiselect("Provider (empty = all)", providers)
max_price = st.sidebar.slider("Max blended price (USD per million tokens)", 0.0, 70.0, 70.0)
min_context = st.sidebar.select_slider(
    "Minimum context length", [0, 8_192, 32_768, 131_072, 262_144, 1_000_000], value=0
)

tab_all, tab_frontier = st.tabs(["All models", "Frontier models"])

with tab_all:
    view = df.filter(
        (pl.col("snapshot_date") == date)
        & pl.col("weights").is_in(weights)
        & (pl.col("blended_usd_per_m") <= max_price)
        & (pl.col("context_length") >= min_context)
    )
    if chosen:
        view = view.filter(pl.col("provider").is_in(chosen))

    c1, c2, c3 = st.columns(3)
    c1.metric("Models shown", view.height)
    if view.height:
        c2.metric("Median input price", f"${view['prompt_usd_per_m'].median():.2f} per M")
        c3.metric("Median output price", f"${view['completion_usd_per_m'].median():.2f} per M")

    st.subheader("Cheapest first")
    st.dataframe(
        view.sort("blended_usd_per_m").select(
            "model_id", "weights", "prompt_usd_per_m", "completion_usd_per_m",
            "blended_usd_per_m", "context_length", "created_date",
        ).to_pandas(),
        width="stretch",
        hide_index=True,
    )

    st.subheader("Median blended price over time")
    if len(dates) < 2:
        st.info("Only one snapshot so far. The trend appears after the next weekly run.")
    else:
        trend = (
            df.group_by(["snapshot_date", "weights"])
            .agg(pl.col("blended_usd_per_m").median())
            .sort("snapshot_date")
            .to_pandas()
            .pivot(index="snapshot_date", columns="weights", values="blended_usd_per_m")
        )
        st.line_chart(trend)

with tab_frontier:
    st.caption("A hand-picked list, edited in src/frontier.py. Price is not a measure of quality.")
    table = analysis.frontier_table(df.filter(pl.col("snapshot_date") == date))
    st.dataframe(
        table.drop("snapshot_date").to_pandas(),
        width="stretch",
        hide_index=True,
    )
    st.bar_chart(
        table.select("model_id", "blended_usd_per_m").to_pandas().set_index("model_id"),
        horizontal=True,
    )
