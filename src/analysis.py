"""Make the charts from data/prices.csv.

Usage:  python src/analysis.py

Writes PNGs to charts/. Which listings are compared is set in `comparable()`
below. With a single snapshot the over-time chart shows one point and a note.
"""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl

from frontier import FRONTIER_IDS

ROOT = Path(__file__).resolve().parent.parent
PRICES_CSV = ROOT / "data" / "prices.csv"
CHART_DIR = ROOT / "charts"
FRONTIER_CSV = ROOT / "data" / "frontier_latest.csv"
README = ROOT / "README.md"
FRONTIER_START = "<!-- FRONTIER_START -->"
FRONTIER_END = "<!-- FRONTIER_END -->"

COLOURS = {"open-weight": "#2a9d8f", "closed": "#e76f51"}
# Context bands as (label, upper limit in tokens, inclusive).
BANDS = [
    ("Up to 32k", 32_768),
    ("33k to 128k", 131_072),
    ("129k to 256k", 262_144),
    ("Over 256k", None),
]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})


def load() -> pl.DataFrame:
    return pl.read_csv(PRICES_CSV, try_parse_dates=True)


def comparable(df: pl.DataFrame) -> pl.DataFrame:
    """Listings that can be compared like for like.

    Keeps paid, text-output, base listings that are not rolling aliases and
    that charge for both input and output. Drops free and variable-priced entries, ":free"/":batch" variants (the same
    model at a different price) and image or audio generators, whose per-token
    prices are not comparable with chat models.
    """
    return df.filter(
        (pl.col("price_status") == "paid")
        & (pl.col("variant") == "base")
        & (~pl.col("is_alias"))
        & (pl.col("prompt_usd_per_m") > 0)
        & (pl.col("completion_usd_per_m") > 0)
        & pl.col("modality").str.ends_with("->text")
    ).with_columns(
        # A common 3:1 input-to-output blend, so one number ranks a model.
        ((3 * pl.col("prompt_usd_per_m") + pl.col("completion_usd_per_m")) / 4).alias(
            "blended_usd_per_m"
        ),
        pl.col("context_length")
        .map_elements(band_for, return_dtype=pl.String)
        .alias("context_band"),
    )


def band_for(tokens: int) -> str:
    for label, upper in BANDS:
        if upper is None or tokens <= upper:
            return label
    return BANDS[-1][0]


def latest(df: pl.DataFrame) -> pl.DataFrame:
    return df.filter(pl.col("snapshot_date") == df["snapshot_date"].max())


def tidy_date_axis(ax, dates) -> None:
    """Put ticks on the snapshot dates themselves while there are only a few."""
    unique = sorted(set(dates))
    if 1 < len(unique) <= 8:
        ax.set_xticks(unique)
    ax.tick_params(axis="x", rotation=30)


def save(fig, name: str) -> None:
    CHART_DIR.mkdir(exist_ok=True)
    fig.savefig(CHART_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"charts/{name}")


def chart_distribution(now: pl.DataFrame, date) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=False)
    for ax, col, title in [
        (axes[0], "prompt_usd_per_m", "Input price"),
        (axes[1], "completion_usd_per_m", "Output price"),
    ]:
        groups = [now.filter(pl.col("weights") == w)[col].to_list() for w in COLOURS]
        box = ax.boxplot(groups, tick_labels=[f"{w}\n(n={len(g)})" for w, g in zip(COLOURS, groups)],
                         patch_artist=True, showfliers=True, medianprops={"color": "black"},
                         flierprops={"markersize": 3, "alpha": 0.5})
        for patch, w in zip(box["boxes"], COLOURS):
            patch.set_facecolor(COLOURS[w])
            patch.set_alpha(0.7)
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_ylabel("USD per million tokens (log scale)")
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"Open-weight vs closed model prices, OpenRouter snapshot {date}")
    save(fig, "price_distribution.png")


def chart_price_vs_context(now: pl.DataFrame, date) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    for w, colour in COLOURS.items():
        sub = now.filter(pl.col("weights") == w)
        ax.scatter(sub["context_length"], sub["blended_usd_per_m"], s=22, alpha=0.65,
                   color=colour, label=f"{w} (n={sub.height})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Context length (tokens, log scale)")
    ax.set_ylabel("Blended price, USD per million tokens (log scale)")
    ax.set_title(f"Price vs context length, OpenRouter snapshot {date}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.text(0.01, -0.02, "Blended price = (3 x input + output) / 4.", fontsize=8, color="grey")
    save(fig, "price_vs_context.png")


def chart_cheapest_by_band(now: pl.DataFrame, date, per_band: int = 5) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    for ax, (band, _) in zip(axes.flat, BANDS):
        top = now.filter(pl.col("context_band") == band).sort("blended_usd_per_m").head(per_band)
        top = top.reverse()  # cheapest ends up at the top of the bar chart
        labels = list(top["model_id"])
        ax.barh(labels, top["blended_usd_per_m"],
                color=[COLOURS[w] for w in top["weights"]], alpha=0.85)
        for y, v in enumerate(top["blended_usd_per_m"]):
            ax.text(v, y, f" {v:.3g}", va="center", fontsize=8)
        n = now.filter(pl.col("context_band") == band).height
        ax.set_title(f"{band} ({n} models)", fontsize=11)
        ax.set_xlabel("Blended USD per million tokens")
        ax.margins(x=0.18)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.85) for c in COLOURS.values()]
    fig.legend(handles, COLOURS.keys(), loc="lower center", ncol=2, frameon=False)
    fig.suptitle(f"Five cheapest models in each context band, OpenRouter snapshot {date}")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    save(fig, "cheapest_by_context_band.png")


def chart_median_over_time(df: pl.DataFrame) -> None:
    medians = (
        df.group_by(["snapshot_date", "weights"])
        .agg(pl.col("blended_usd_per_m").median().alias("median"), pl.len().alias("n"))
        .sort("snapshot_date")
    )
    n_snapshots = df["snapshot_date"].n_unique()
    fig, ax = plt.subplots(figsize=(9, 5))
    for w, colour in COLOURS.items():
        sub = medians.filter(pl.col("weights") == w)
        ax.plot(sub["snapshot_date"], sub["median"], marker="o", color=colour, label=w)
        if n_snapshots == 1:
            ax.annotate(f"${sub['median'][0]:.2f}", (sub["snapshot_date"][0], sub["median"][0]),
                        textcoords="offset points", xytext=(8, 0), va="center")
    if n_snapshots == 1:
        first = df["snapshot_date"][0]
        ax.set_xlim(first - timedelta(days=8), first + timedelta(days=8))
        ax.set_xticks([first])
    if n_snapshots > 1:
        tidy_date_axis(ax, df["snapshot_date"].to_list())
    ax.set_ylabel("Median blended price, USD per million tokens")
    ax.set_title("Median model price over time (weekly snapshots)")
    ax.grid(alpha=0.3)
    ax.legend()
    if n_snapshots == 1:
        ax.text(0.5, 0.5, "Only one snapshot so far.\nThe lines appear after the next weekly run.",
                transform=ax.transAxes, ha="center", va="center", fontsize=11, color="grey")
    fig.text(0.01, -0.07, "The set of models changes between snapshots, so this mixes price cuts with new launches.",
             fontsize=8, color="grey")
    save(fig, "median_price_over_time.png")


def frontier_table(df: pl.DataFrame) -> pl.DataFrame:
    """The frontier models in the latest snapshot, dearest first."""
    now = latest(df)
    missing = [m for m in FRONTIER_IDS if m not in now["model_id"].to_list()]
    if missing:
        print(f"Warning: not comparable in the latest snapshot, skipped: {', '.join(missing)}")
    return (
        now.filter(pl.col("model_id").is_in(FRONTIER_IDS))
        .select("snapshot_date", "model_id", "weights", "prompt_usd_per_m",
                "completion_usd_per_m", pl.col("blended_usd_per_m").round(6),
                "context_length", "created_date")
        .sort("blended_usd_per_m", descending=True)
    )


def money(x: float) -> str:
    return f"${x:,.2f}" if x >= 0.1 else f"${x:.3f}"


def context_label(tokens: int) -> str:
    if tokens >= 1_000_000:
        return f"{tokens / 1_000_000:.2f}".rstrip("0").rstrip(".") + "M"
    return f"{round(tokens / 1000)}k"


def frontier_markdown(table: pl.DataFrame) -> str:
    date = table["snapshot_date"][0]
    lines = [
        f"Snapshot of {date}, USD per million tokens, dearest first.",
        "",
        "| Model | Weights | Input | Output | Blended | Context | Released |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in table.iter_rows(named=True):
        lines.append(
            f"| `{r['model_id']}` | {r['weights']} | {money(r['prompt_usd_per_m'])} | "
            f"{money(r['completion_usd_per_m'])} | {money(r['blended_usd_per_m'])} | "
            f"{context_label(r['context_length'])} | {r['created_date']} |"
        )
    return "\n".join(lines)


def update_readme(table: pl.DataFrame) -> None:
    """Replace the text between the FRONTIER markers in README.md."""
    text = README.read_text()
    if FRONTIER_START not in text or FRONTIER_END not in text:
        print("README has no FRONTIER markers, so the table was not updated")
        return
    head, rest = text.split(FRONTIER_START, 1)
    _, tail = rest.split(FRONTIER_END, 1)
    README.write_text(f"{head}{FRONTIER_START}\n{frontier_markdown(table)}\n{FRONTIER_END}{tail}")
    print("README.md frontier table")


def chart_frontier_prices(table: pl.DataFrame) -> None:
    ordered = table.sort("blended_usd_per_m")  # dearest ends up at the top
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(ordered["model_id"], ordered["blended_usd_per_m"],
            color=[COLOURS[w] for w in ordered["weights"]], alpha=0.85)
    for y, r in enumerate(ordered.iter_rows(named=True)):
        ax.text(r["blended_usd_per_m"], y,
                f"  {money(r['blended_usd_per_m'])}  (in {money(r['prompt_usd_per_m'])}, out {money(r['completion_usd_per_m'])})",
                va="center", fontsize=8)
    ax.set_xlabel("Blended price, USD per million tokens")
    ax.margins(x=0.45)
    ax.grid(axis="x", alpha=0.3)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.85) for c in COLOURS.values()]
    ax.legend(handles, COLOURS.keys(), loc="lower right")
    ax.set_title(f"Frontier models: blended price, OpenRouter snapshot {table['snapshot_date'][0]}")
    fig.text(0.01, -0.02, "Blended price = (3 x input + output) / 4. Price is not a measure of quality.",
             fontsize=8, color="grey")
    save(fig, "frontier_prices.png")


def chart_frontier_over_time(df: pl.DataFrame) -> None:
    hist = df.filter(pl.col("model_id").is_in(FRONTIER_IDS))
    n_snapshots = hist["snapshot_date"].n_unique()
    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for i, model_id in enumerate(FRONTIER_IDS):
        sub = hist.filter(pl.col("model_id") == model_id).sort("snapshot_date")
        if sub.is_empty():
            continue
        marker = "s" if sub["weights"][0] == "open-weight" else "o"
        x = sub["snapshot_date"].to_list()
        if n_snapshots == 1:
            # Nudge the points sideways so models with the same price don't hide each other.
            x = [d + timedelta(days=(i - len(FRONTIER_IDS) / 2) * 0.9) for d in x]
        ax.plot(x, sub["blended_usd_per_m"], marker=marker,
                color=cmap((i * 2) % 20 + (i * 2) // 20), label=model_id, linewidth=1.5)
    ax.set_yscale("log")
    if n_snapshots == 1:
        first = hist["snapshot_date"][0]
        ax.set_xlim(first - timedelta(days=8), first + timedelta(days=8))
        ax.set_xticks([first])
        ax.set_xlabel("Only one snapshot so far (points nudged sideways for legibility). Lines appear after the next weekly run.",
                      color="grey", fontsize=9)
    if n_snapshots > 1:
        tidy_date_axis(ax, hist["snapshot_date"].to_list())
    ax.set_ylabel("Blended price, USD per million tokens (log scale)")
    ax.set_title("Frontier models: blended price over time")
    ax.grid(alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, frameon=False,
              title="Squares = open-weight, circles = closed", title_fontsize=8)
    save(fig, "frontier_price_over_time.png")


def main() -> None:
    df = comparable(load())
    now = latest(df)
    date = now["snapshot_date"][0]
    print(f"Using {now.height} comparable listings from the {date} snapshot")
    chart_distribution(now, date)
    chart_price_vs_context(now, date)
    chart_cheapest_by_band(now, date)
    chart_median_over_time(df)

    table = frontier_table(df)
    table.write_csv(FRONTIER_CSV)
    print("data/frontier_latest.csv")
    chart_frontier_prices(table)
    chart_frontier_over_time(df)
    update_readme(table)


if __name__ == "__main__":
    main()
