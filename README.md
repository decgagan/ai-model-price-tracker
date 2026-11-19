# AI model price tracker

A weekly snapshot of what AI models cost on [OpenRouter](https://openrouter.ai/models), saved as tidy CSV files, with charts comparing open-weight and closed models.

## Why

AI model prices are moving fast: new models launch every week and old ones get cheaper. OpenRouter only shows today's prices, so there's no history to look back on. This project saves a snapshot every week, so the dataset grows on its own and the trends become visible over time.

## How it works

- `src/snapshot.py` calls OpenRouter's free public API (`https://openrouter.ai/api/v1/models`, no key needed) and tidies the response into one row per listing. It writes `data/snapshots/YYYY-MM-DD.csv` and adds the rows to `data/prices.csv`. Running it twice on the same day replaces that day's rows instead of duplicating them.
- `src/analysis.py` reads `data/prices.csv` and draws the charts in `charts/`.
- `.github/workflows/snapshot.yml` is a GitHub Action that runs both scripts every Monday at 06:00 UTC (and on demand from the Actions tab), then commits the new data and charts back to the repo.
- `app.py` is a small Streamlit app for filtering and exploring the data.

### The data

| Column | Meaning |
|---|---|
| `snapshot_date` | Date the snapshot was taken (UTC) |
| `model_id`, `name`, `provider` | OpenRouter's id, display name, and the provider taken from the id prefix |
| `variant` | `base`, or the suffix after `:` in the id, such as `free` or `batch` |
| `is_alias` | `true` for rolling aliases such as `~openai/gpt-astra-latest` |
| `price_status` | `paid`, `free`, or `variable` (see below) |
| `prompt_usd_per_m`, `completion_usd_per_m` | Input and output price in USD per million tokens |
| `context_length` | Context window in tokens |
| `created_date` | When OpenRouter added the model |
| `modality` | Inputs and outputs, for example `text+image->text` |
| `hugging_face_id` | Hugging Face id, if OpenRouter lists one |
| `weights` | `open-weight` or `closed` (a heuristic, see below) |

**Open-weight or closed?** A model is labelled `open-weight` if OpenRouter lists a Hugging Face id for it, which means the weights are published. Otherwise it's labelled `closed`.

**Free and variable prices.** Listings with a zero price are marked `free`. OpenRouter's router models (such as `openrouter/auto`) use a negative placeholder price because their cost depends on the model they pick. These are marked `variable` and their prices are left blank. Free and variable listings stay in the data but are left out of the charts.

**What the charts compare.** To keep comparisons fair, the charts use only paid, base listings that charge for both input and output and produce text. That leaves out `:free` and `:batch` variants (the same model at a different price), rolling aliases, and image or audio generators. A model's single "blended" price is (3 × input + output) / 4.

## Run it locally

```bash
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/snapshot.py           # save today's snapshot
python src/analysis.py           # redraw the charts

pip install -r requirements-app.txt
streamlit run app.py             # optional explorer
```

Tested with Python 3.13, Polars 2.1.0, requests 2.34.2 and matplotlib 3.11.2.

## First findings

From the first snapshot, taken on 19 November 2026 (480 listings, of which 328 were comparable):

- **Open-weight models are much cheaper at the median.** The median open-weight model costs $0.20 per million input tokens and $0.75 per million output tokens. For closed models it's $1.25 and $5.00.
- **The price range is huge.** The cheapest comparable model, `inclusionai/ling-3.0-tiny`, has a blended price of about $0.02 per million tokens. The dearest, `openai/gpt-5.4-pro` and `openai/gpt-5.5-pro`, charge $30 for input and $180 for output, which blends to $67.50.
- **Long context costs more.** The median blended price is $0.36 for models with up to 32k tokens of context and $1.65 for models above 256k.
- **About half the comparable models publish their weights.** 161 of the 328 are labelled open-weight, so open models are a big part of what's on offer.

| ![Price distribution](charts/price_distribution.png) | ![Price vs context](charts/price_vs_context.png) |
|---|---|
| ![Cheapest by context band](charts/cheapest_by_context_band.png) | ![Median price over time](charts/median_price_over_time.png) |

The over-time chart shows a single point until more weekly snapshots have been collected.

## Limitations

- **The open-weight label is a heuristic.** A missing Hugging Face id doesn't prove a model is closed, and a listed one doesn't mean the licence allows everything. Check the licence before relying on a label.
- **OpenRouter isn't the whole market.** It lists the models it offers, and not every provider or price. Direct prices from the model makers, enterprise deals and discounts aren't included.
- **Prices are list prices for text tokens.** Caching, images, audio, web search and extra charges for very long prompts aren't captured.
- **The set of models changes.** Median prices over time mix real price cuts with new launches and retirements.
- **The history starts on 19 November 2026.** Earlier prices aren't available.
