"""Save a dated snapshot of OpenRouter model prices.

Calls the free public OpenRouter models API (no key needed), tidies the
response into one row per listing and writes:

  data/snapshots/YYYY-MM-DD.csv   this run's snapshot
  data/prices.csv                 every snapshot stacked together

Running it twice on the same day replaces that day's rows rather than
duplicating them.

Usage:  python src/snapshot.py
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import polars as pl
import requests

API_URL = "https://openrouter.ai/api/v1/models"
ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT_DIR = ROOT / "data" / "snapshots"
PRICES_CSV = ROOT / "data" / "prices.csv"

COLUMNS = [
    "snapshot_date",
    "model_id",
    "name",
    "provider",
    "variant",
    "is_alias",
    "price_status",
    "prompt_usd_per_m",
    "completion_usd_per_m",
    "context_length",
    "created_date",
    "modality",
    "hugging_face_id",
    "weights",
]

SCHEMA = {
    "snapshot_date": pl.Date,
    "model_id": pl.String,
    "name": pl.String,
    "provider": pl.String,
    "variant": pl.String,
    "is_alias": pl.Boolean,
    "price_status": pl.String,
    "prompt_usd_per_m": pl.Float64,
    "completion_usd_per_m": pl.Float64,
    "context_length": pl.Int64,
    "created_date": pl.Date,
    "modality": pl.String,
    "hugging_face_id": pl.String,
    "weights": pl.String,
}


def fetch_models() -> list[dict]:
    """Download the model list from OpenRouter."""
    response = requests.get(API_URL, timeout=30)
    response.raise_for_status()
    models = response.json()["data"]
    if not models:
        raise RuntimeError("OpenRouter returned an empty model list")
    return models


def per_million(price: str | None) -> float | None:
    """OpenRouter quotes USD per token as a string; convert to USD per million."""
    if price in (None, ""):
        return None
    return round(float(price) * 1_000_000, 6)


def price_status(prompt: float | None, completion: float | None) -> str:
    """paid     both prices are positive
    free     both prices are exactly zero
    variable a negative price (OpenRouter's router models, whose cost depends
             on the model they pick) or a missing price: excluded from analysis
    """
    if prompt is None or completion is None or prompt < 0 or completion < 0:
        return "variable"
    if prompt == 0 and completion == 0:
        return "free"
    return "paid"


def tidy(models: list[dict], snapshot_date) -> pl.DataFrame:
    rows = []
    for m in models:
        model_id = m["id"]
        # "~" marks a rolling alias such as ~openai/gpt-astra-latest.
        is_alias = model_id.startswith("~")
        provider = model_id.lstrip("~").split("/")[0]
        # A ":" suffix marks a variant of the same model, e.g. ":free", ":batch".
        variant = model_id.split(":", 1)[1] if ":" in model_id else "base"
        pricing = m.get("pricing") or {}
        prompt = per_million(pricing.get("prompt"))
        completion = per_million(pricing.get("completion"))
        status = price_status(prompt, completion)
        if status == "variable":
            # OpenRouter uses -1 as a placeholder, not a real price.
            prompt = completion = None
        hf_id = m.get("hugging_face_id") or None
        created = m.get("created")
        rows.append(
            {
                "snapshot_date": snapshot_date,
                "model_id": model_id,
                "name": m.get("name"),
                "provider": provider,
                "variant": variant,
                "is_alias": is_alias,
                "price_status": status,
                "prompt_usd_per_m": prompt,
                "completion_usd_per_m": completion,
                "context_length": m.get("context_length"),
                "created_date": (
                    datetime.fromtimestamp(created, tz=timezone.utc).date()
                    if created
                    else None
                ),
                "modality": (m.get("architecture") or {}).get("modality"),
                "hugging_face_id": hf_id,
                # Heuristic: a Hugging Face id means the weights are published.
                "weights": "open-weight" if hf_id else "closed",
            }
        )
    return pl.DataFrame(rows, schema=SCHEMA).select(COLUMNS).sort("model_id")


def append_to_history(snapshot: pl.DataFrame) -> pl.DataFrame:
    """Add the snapshot to data/prices.csv, replacing any rows from the same day."""
    snapshot_date = snapshot["snapshot_date"][0]
    if PRICES_CSV.exists():
        history = pl.read_csv(PRICES_CSV, schema=SCHEMA)
        history = history.filter(pl.col("snapshot_date") != snapshot_date)
        combined = pl.concat([history, snapshot])
    else:
        combined = snapshot
    combined = combined.sort(["snapshot_date", "model_id"])
    combined.write_csv(PRICES_CSV)
    return combined


def main() -> int:
    snapshot_date = datetime.now(timezone.utc).date()
    snapshot = tidy(fetch_models(), snapshot_date)

    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    snapshot.write_csv(SNAPSHOT_DIR / f"{snapshot_date}.csv")
    history = append_to_history(snapshot)

    counts = snapshot.group_by("price_status").len().sort("price_status")
    summary = ", ".join(f"{r[0]}: {r[1]}" for r in counts.iter_rows())
    print(f"Snapshot {snapshot_date}: {snapshot.height} listings ({summary})")
    print(f"data/prices.csv now holds {history['snapshot_date'].n_unique()} snapshot(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
