# Amazon Price Predictor: data curation

A reproducible pipeline that turns raw Amazon product metadata
([McAuley-Lab/Amazon-Reviews-2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023))
into a clean, balanced dataset for **predicting a product's price from its description**,
and publishes it to the Hugging Face Hub.

| | |
|---|---|
| **Output** | `train` / `validation` / `test` splits (`full`) plus a small `lite` copy for quick experiments |
| **Size** | 40,000 products (36,000 / 2,000 / 2,000), lite 4,800 (4,000 / 400 / 400) |
| **Categories** | 32 Amazon categories, balanced so none dominates |
| **Hub dataset** | [`ebaixcode/amazon-price-predictor`](https://huggingface.co/datasets/ebaixcode/amazon-price-predictor) (private) |

---

## Contents

1. [Quick start: just use the dataset](#1-quick-start-just-use-the-dataset)
2. [Download the dataset to your workspace](#2-download-the-dataset-to-your-workspace)
3. [Dataset structure](#3-dataset-structure)
4. [Run the pipeline yourself](#4-run-the-pipeline-yourself)
5. [What the pipeline does](#5-what-the-pipeline-does)
6. [Configuration](#6-configuration)
7. [Errors and how to fix them](#7-errors-and-how-to-fix-them)
8. [Publish to Hugging Face](#8-publish-to-hugging-face)
9. [Project layout](#9-project-layout)
10. [Source data, license and citation](#10-source-data-license-and-citation)
11. [Pre-processing: structured summaries](#11-pre-processing-structured-summaries)
12. [Training and evaluation](#12-training-and-evaluation)

---

## 1. Quick start: just use the dataset

```bash
pip install datasets huggingface_hub
hf auth login                    # the dataset is private: log in with an account that has access
```

```python
from datasets import load_dataset

full = load_dataset("ebaixcode/amazon-price-predictor")            # "full" is the default config
lite = load_dataset("ebaixcode/amazon-price-predictor", "lite")    # small copy for fast experiments

train, validation, test = full["train"], full["validation"], full["test"]
print(train[0]["text"][:200], "->", train[0]["price"])
```

As pandas:

```python
df = full["train"].to_pandas()
```

Without the `datasets` library (parquet straight from the Hub):

```python
import pandas as pd
df = pd.read_parquet("hf://datasets/ebaixcode/amazon-price-predictor/full/train-00000-of-00001.parquet")
```

## 2. Download the dataset to your workspace

All the files (parquet, one per split) into a local folder:

```bash
hf download ebaixcode/amazon-price-predictor --repo-type dataset --local-dir ./data/amazon-price-predictor
```

or from Python:

```python
from huggingface_hub import snapshot_download

path = snapshot_download(
    "ebaixcode/amazon-price-predictor",
    repo_type="dataset",
    local_dir="./data/amazon-price-predictor",
    allow_patterns=["lite/*"],          # optional: only the lite config
)
```

Then load the local copy, with no network needed:

```python
from datasets import load_dataset
full = load_dataset("parquet", data_dir="./data/amazon-price-predictor/full")
```

Or save a loaded dataset to disk in Arrow format:

```python
full.save_to_disk("./data/full")            # later: datasets.load_from_disk("./data/full")
```

## 3. Dataset structure

Two configs, each with `train` / `validation` / `test`:

| Config | train | validation | test |
|---|---:|---:|---:|
| `full` (default) | 36,000 | 2,000 | 2,000 |
| `lite` | 4,000 | 400 | 400 |

`lite` is the first part of each `full` split, so lite test products are also in full test,
never in full train.

| Column | Type | Description |
|---|---|---|
| `title` | string | Product title |
| `category` | string | Amazon category (the source file), e.g. `Musical Instruments` |
| `price` | float64 | Price in US dollars, the **target** ($0.50 to $999.49) |
| `text` | string | Title + description + features + details, cleaned, 400 to 4,000 characters |
| `weight_lbs` | float64 / null | Weight in pounds parsed from the details; null when unknown (~21%) |

Example:

```python
{
  "title": "Pearl Hi-Hat Stand (H1030S)",
  "category": "Musical Instruments",
  "price": 159.99,
  "text": "Pearl Hi-Hat Stand (H1030S)\nPearl's H1030S single-braced hi-hat stand is built for ...",
  "weight_lbs": 9.68
}
```

## 4. Run the pipeline yourself

### Requirements

- Python 3.12, [uv](https://docs.astral.sh/uv/)
- The raw metadata files in `src/data_curation/raw/` (not in git, see below)

### Setup

```bash
git clone https://github.com/ebaigeslen/price-predictor.git
cd price-predictor
uv sync                              # installs everything, including JupyterLab
cp .env.example .env                 # then fill in HF_TOKEN (only needed to publish)
```

### Raw data

Put one `meta_<Category>.jsonl` file per category in `src/data_curation/raw/`
(e.g. `meta_All_Beauty.jsonl`). This project uses the first 10,000 products of each category file
from [McAuley-Lab/Amazon-Reviews-2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023):

```python
from itertools import islice
from pathlib import Path
from huggingface_hub import hf_hub_download

RAW = Path("src/data_curation/raw"); RAW.mkdir(parents=True, exist_ok=True)
for name in ["All_Beauty", "Automotive", "Appliances"]:          # add the categories you want
    src = hf_hub_download("McAuley-Lab/Amazon-Reviews-2023", f"raw/meta_categories/meta_{name}.jsonl", repo_type="dataset")
    with open(src, encoding="utf-8") as f, open(RAW / f"meta_{name}.jsonl", "w", encoding="utf-8") as out:
        out.writelines(islice(f, 10_000))
```

### Run

Open the notebook and run the cells top to bottom:

```bash
uv run jupyter lab src/app/main.ipynb
```

```python
from data_curation import config
from data_curation.pipeline import run_pipeline

result = run_pipeline(config.CATEGORIES)     # or run_pipeline(["All Beauty", "Automotive", ...])
result.sizes()
```

```
[1/9] check categories ... ✅ 34 categories found in raw/
[2/9] load ... ✅ 315,169 raw products
[3/9] clean ... ✅ 136,262 products kept
   ⚠️  no usable products (no price / too little text) in: Magazine Subscriptions, Subscription Boxes
[4/9] dedupe ... ✅ 135,838 unique products
[5/9] balance ... ✅ 40,000 products from 32 categories
[6/9] split ... ✅ 36,000 / 2,000 / 2,000 (train / validation / test)
[7/9] lite ... ✅ 4,000 / 400 / 400 (lite train / validation / test)
[8/9] validate ... ✅ full and lite splits passed every check
[9/9] save ... ✅ 6 files written to src/data_curation/output
```

The splits are saved as JSON Lines in `src/data_curation/output/`
(`train.jsonl`, `validation.jsonl`, `test.jsonl`, `lite_*.jsonl`). Read them back with:

```python
from data_curation.pipeline import load_splits
splits = load_splits()          # {"train": [Product, ...], "validation": [...], ...}
```

The same seed (`SEED = 42`) gives the same dataset on every run.

## 5. What the pipeline does

| Step | Module | What happens |
|---|---|---|
| 1. check categories | `pipeline.py` | Every requested category must have a raw file; typos get a "did you mean" hint |
| 2. load | `ingest.py` | Reads the JSON Lines files and gives every product the same fields and types |
| 3. clean | `clean.py`, `process.py` | Drops products with no price, a price outside $0.50 to $999.49, or under 400 characters of text. Builds `text` from title + description + features + details, removes junk detail keys and product codes (e.g. `B07XJ8C8F5`), cuts each field to 3,000 and the total to 4,000 characters, parses weight into pounds. Runs one category per CPU core |
| 4. dedupe | `dedupe.py` | Removes repeated titles, then repeated texts (which copy is kept is random but fixed by the seed) |
| 5. balance | `balance.py` | Picks 40,000 products: every category gets an **equal share** (smaller categories are kept whole). Inside a category, crowded price and length ranges are picked less often, so expensive and long-description products are not drowned out by cheap ones |
| 6. split | `split.py` | Sorts by category, then price, then length, and deals products out evenly, so train, validation and test have the **same mix** of categories, prices and lengths |
| 7. lite | `split.py` | The first part of each split; same mix, still no overlap |
| 8. validate | `validate.py` | 7 checks (below), all run, ✅ / ❌ report |
| 9. save | `pipeline.py` | Writes the six `.jsonl` files |

**Effect of balancing** (before, after cleaning and dedupe → after):

| | Before | After |
|---|---:|---:|
| Biggest ÷ smallest category | 22× | 3.7× |
| Median price | $18 | $25 |
| Products under $50 | 84% | 68% |
| Products over $200 | 2.8% | 8.2% |

**Validation checks** (step 8), run on full and lite:

1. no missing title, text or price
2. every price between `MIN_PRICE` and `MAX_PRICE`
3. every text length between `MIN_CHARS` and `MAX_CHARS_TOTAL`
4. every category is one that was loaded
5. no title in more than one split (no leakage)
6. split sizes match the config
7. validation and test average prices within 10% of train's

## 6. Configuration

Every constant lives in [`src/data_curation/config.py`](src/data_curation/config.py):

| Setting | Value | Meaning |
|---|---|---|
| `CATEGORIES` | every file in `raw/` | Categories to load |
| `MIN_PRICE`, `MAX_PRICE` | 0.50, 999.49 | Price range kept |
| `MIN_CHARS`, `MAX_CHARS_TOTAL` | 400, 4,000 | Text length range |
| `MAX_CHARS_PER_FIELD` | 3,000 | Cut for each of description / features |
| `REMOVE_DETAIL_KEYS` | Part Number, Best Sellers Rank, ... | Detail fields that say nothing about price |
| `SAMPLE_SIZE` | 40,000 | Products kept after balancing |
| `PRICE_FLATTEN`, `LENGTH_FLATTEN` | 1.5, 0.5 | How strongly crowded price / length ranges are picked less (0 = off) |
| `PRICE_BINS`, `LENGTH_BINS` | 10, 6 | Bins used for that |
| `VALIDATION_SIZE`, `TEST_SIZE` | 2,000, 2,000 | Train gets the rest |
| `LITE_TRAIN_SIZE`, `LITE_VALIDATION_SIZE`, `LITE_TEST_SIZE` | 4,000, 400, 400 | Lite sizes |
| `HF_DATASET_NAME`, `HF_PRIVATE` | amazon-price-predictor, True | Hub repo name and visibility |
| `SEED` | 42 | Makes every random step repeatable |

> If you load fewer categories, lower `SAMPLE_SIZE` (about 30% of the products left after dedupe)
> and the split and lite sizes with it, otherwise step 5 stops with a message telling you so.

## 7. Errors and how to fix them

If a step fails, the pipeline prints which step and why, stops, and saves nothing:

| Message | Fix |
|---|---|
| `❌ step 1/9 'check categories' failed: no raw file for 'Automotve' (did you mean 'Automotive'?)` | Fix the name, or add the raw file |
| `❌ step 3/9 'clean' failed: no product survived cleaning` | The categories have no prices or too little text (e.g. Subscription Boxes); pick others |
| `❌ step 5/9 'balance' failed: SAMPLE_SIZE 40,000 must be smaller than the 7,339 products` | Add categories or lower `SAMPLE_SIZE` (and split sizes) in `config.py` |
| `❌ step 8/9 'validate' failed` + ✅ / ❌ report | Read the report; each failed check names up to 3 bad products |

## 8. Publish to Hugging Face

Publishing is separate from the pipeline: run it after `run_pipeline` has saved the splits.

`.env` in the project root (see `.env.example`):

```env
HF_TOKEN=hf_...                  # a token with WRITE access: https://huggingface.co/settings/tokens
HF_DATASET_REPO=                 # optional, e.g. my-org/my-dataset; empty = <your username>/amazon-price-predictor
```

```python
from data_curation.publish import publish
publish()                        # or publish(private=False)
```

This pushes the `full` and `lite` configs as parquet and uploads the dataset card
(`src/data_curation/dataset_card.md`, with statistics filled in from the data).
Running it again replaces the previous version; the Hub keeps the history.
The upload itself is the shared `hub.publish_datasets` (`src/hub/`), which the pre-processing step also uses
(see [section 11](#11-pre-processing-structured-summaries)).

To update only the dataset card (after editing `dataset_card.md`), without re-uploading the data:

```python
from data_curation.publish import publish_card
publish_card()
```

## 9. Project layout

```
pricepredictor/
├── .env.example               # settings needed to publish
├── pyproject.toml, uv.lock    # dependencies (uv)
└── src/
    ├── app/
    │   ├── main.ipynb         # runs the pipelines and publishes (no step-by-step calls)
    │   └── charts.py          # price / category / split charts
    ├── hub/
    │   ├── publish.py         # shared Hugging Face upload: publish_datasets, publish_card
    │   └── evaluate.py        # shared evaluation: evaluate(predictor, test), compare(results)
    ├── training/
    │   ├── data.py            # load_items / load_test from data_preprocess/output/ (shared by every model)
    │   └── linear_regression/ # family: bag of words + 3 regressors
    │       ├── bag_of_words.py, config.py   # shared: text -> word counts, train / predict / save, show inputs
    │       ├── linear_regression.py         # one script per algorithm: train, predict, save, evaluate
    │       ├── random_forest.py
    │       ├── xgboost_model.py
    │       └── saved/                       # trained models (git-ignored)
    ├── data_preprocess/
    │   ├── config.py          # every constant (LLM, prompt, field limits, lite sizes, Hub repo)
    │   ├── pipeline.py        # run_pipeline, load_splits
    │   ├── batch.py           # load curated, batch files, OpenAI Batch API
    │   ├── clean.py           # parse + clean the LLM answers
    │   ├── validate.py        # record format + split checks
    │   ├── publish.py         # push to the Hub
    │   ├── reference.py       # ready-made ed-donner/items_* in the same format
    │   ├── dataset_card.md    # Hub README template
    │   ├── batch/             # LLM inputs / outputs (git-ignored)
    │   └── output/            # final splits (git-ignored)
    └── data_curation/
        ├── config.py          # every constant
        ├── pipeline.py        # run_pipeline, load_splits
        ├── ingest.py          # 2 load raw files
        ├── clean.py, process.py   # 3 clean (parallel)
        ├── dedupe.py          # 4
        ├── balance.py         # 5
        ├── split.py           # 6-7
        ├── validate.py        # 8
        ├── schema.py          # Product (pydantic)
        ├── publish.py         # push to the Hub
        ├── dataset_card.md    # Hub README template
        ├── raw/               # input  (git-ignored)
        └── output/            # output (git-ignored)
```

## 10. Source data, license and citation

Built from the product metadata of **Amazon Reviews 2023** (McAuley Lab, UC San Diego). Use of the
data is subject to that dataset's terms; this repository only filters, cleans and resamples it.

```bibtex
@article{hou2024bridging,
  title   = {Bridging Language and Items for Retrieval and Recommendation},
  author  = {Hou, Yupeng and Li, Jiacheng and He, Zhankui and Yan, An and Chen, Xiusi and McAuley, Julian},
  journal = {arXiv preprint arXiv:2403.03952},
  year    = {2024}
}
```

---

## 11. Pre-processing: structured summaries

`src/data_preprocess/` rewrites every curated product into a short, fixed-format summary with an LLM,
which is what the price model trains on:

```
Title: Rewritten short precise title
Category: Electronics
Brand: Brand name
Description: 1 sentence description
Details: 1 sentence on features
```

| Step | Our pipeline (`src/data_preprocess/`) | Ready-made alternative |
|---|---|---|
| input | `batch/input/batch_*.jsonl`: our 40,000 curated products, 1,000 per file | not included |
| LLM | `batch_run()`: OpenAI Batch API (`gpt-4o-mini`), one batch at a time | already done |
| output | `batch/output/batch_*.jsonl`: raw LLM answers | `summary` column of [`ed-donner/items_full`](https://huggingface.co/datasets/ed-donner/items_full) (820,000) / [`items_lite`](https://huggingface.co/datasets/ed-donner/items_lite) (22,000) |
| clean | `clean()` -> `batch/clean/<split>.jsonl` | `Item.from_hub(dataset)` / `load_reference(dataset)` |
| check | `validate()` | `validate_records(...)` |

Both sides end with the same columns (`title, category, brand, description, details, text, price`) and pass
the same validation, so a model can train on either. The `ed-donner/items_*` datasets contain only the
**output** (their source text columns are empty), so they cannot be re-run through our batch step; to
reproduce the whole chain from raw data, run our pipeline (needs `OPENAI_API_KEY` in `.env`; about 4 h).

```python
from data_preprocess.reference import Item

train, val, test = Item.from_hub("ed-donner/items_lite")      # or "ed-donner/items_full"
print(test[0].summary, test[0].price)
```

Run the whole chain with one call (from `src/app/main.ipynb`), then publish:

```python
from data_preprocess.pipeline import run_pipeline as run_preprocess
from data_preprocess.publish import publish as publish_preprocessed

preprocessed = run_preprocess()    # load curated -> batch files -> LLM batches -> clean -> validate -> lite -> save
publish_preprocessed()             # full + lite configs and a dataset card -> <you>/amazon-price-predictor-preprocessed
```

- `run_preprocess(hf_config="lite")` works on the curated lite config; `source="local"` reads
  `src/data_curation/output/` instead of the Hub.
- Finished batches are kept, so a re-run only sends what is missing (none: no `OPENAI_API_KEY` needed).
  Batch files that do not match the loaded products stop the run; `overwrite_batches=True` rebuilds them.
- Validation fails the run if any record breaks the five-field format, a price is outside the curated range,
  a summary appears in more than one split, or a split kept less than 95% of its curated products.
- The final splits go to `src/data_preprocess/output/` (`train`, `validation`, `test`, `lite_*`).
- **Already pre-processed?** `publish_preprocessed()` only reads the files in `src/data_preprocess/output/`;
  it does not run the pipeline. Re-run the pipeline first only if you changed the cleaning / validation
  rules or edited the output files (`publish` uploads them as they are, without validating).
- Set `HF_PREPROCESSED_REPO=user/name` in `.env` to choose the repo. Both pipelines publish through the shared
  `src/hub/` package (`hub.publish_datasets`).

---

## 12. Training and evaluation

The aim is to compare families of algorithms on the same pre-processed data and the same test items.
Each family has its own folder under `src/training/`, with one script per algorithm:

| Folder | Algorithms | Features |
|---|---|---|
| `training/linear_regression/` | Linear Regression, Random Forest, XGBoost (scikit-learn, xgboost) | bag of words of `text`: the 2,000 most common words and word pairs |
| `training/neural_network/` | Vanilla neural network (8 linear layers), deep neural network (8 residual blocks of 512 neurons, dropout) (PyTorch) | bag of words of `text`: 5,000 hashed columns |

Every trained model is a **predictor**: `model(item) -> price in dollars`. The shared evaluator in
`src/hub/evaluate.py` scores any predictor the same way:

```python
from hub.evaluate import evaluate, compare

metrics = evaluate(model, test)     # runs the model on each test item (without its price), plots
                                    # predicted vs true price, title shows price error, RMSE and R²
compare({"Linear Regression": m1, "Random Forest": m2, "XGBoost": m3})   # one table, best first
```

Points are green when the prediction is within $40 or 20% of the true price, orange within $80 or 40%, red
otherwise; `hits` is the share of green points. The linear regression family trains on `log(1 + price)` (prices range from
$0.50 to $999), and predictions are turned back into dollars. The vanilla
neural network trains on the price in dollars directly, the deep one on the normalised log price.

**Train:** each algorithm is one script that trains, predicts and ends with the evaluation results:

| Algorithm | Script | Run (from `src/`) |
|---|---|---|
| Linear Regression | `training/linear_regression/linear_regression.py` | `python -m training.linear_regression.linear_regression` |
| Random Forest | `training/linear_regression/random_forest.py` | `python -m training.linear_regression.random_forest` |
| XGBoost | `training/linear_regression/xgboost_model.py` | `python -m training.linear_regression.xgboost_model` |
| Vanilla Neural Network | `training/neural_network/vanilla_neural_network.py` | `python -m training.neural_network.vanilla_neural_network` |
| Deep Neural Network | `training/neural_network/deep_neural_network.py` | `python -m training.neural_network.deep_neural_network` |

Each script prints the model input (`text`) and target (`price`), trains and saves the model
(`saved/<name>.joblib`), shows what the bag of words sees and what the model learned (word weights or
importances), prints input -> output examples, and **ends with the global evaluation** `evaluate(model, test)`.
From a notebook, `run()` in a script does the same and returns the metrics. The three share only the data
(`training/data.py`) and the bag of words (`bag_of_words.py`, `config.py`); each keeps its own settings
(`PARAMS`) in its script.

**Evaluate from main:** five cells of of `src/app/main.ipynb` show each algorithm's evaluation graph
separately, from its saved model. Each cell runs on its own:

```python
from hub.evaluate import evaluate
from training.data import load_test
from training.linear_regression import random_forest          # or linear_regression, xgboost_model

random_forest_results = evaluate(random_forest.load(), load_test())
```

`compare({...})` from `hub.evaluate` puts several results in one table, and `predictors()` from
`training.linear_regression` loads all three saved models at once.

`train(train_items)` / `load()` in each script train and save / load just the model.


## 13. Fine-tuning data (QLoRA, Llama 3.2 3B)

`src/training/llm/prepare.py` turns the pre-processed summaries into prompt / completion pairs for fine-tuning
`meta-llama/Llama-3.2-3B`. Data only, no training. Needs `HF_TOKEN` in `.env` with access to the gated model.

| Field | Value |
|---|---|
| `prompt` | `What does this cost to the nearest dollar?`, blank line, the summary, blank line, `Price is $` |
| `completion` | the price only: rounded to the nearest dollar for train and validation (`"20.00"`), the real price for test (`"19.95"`) |

```python
from training.llm import prepare

counts = prepare.count_tokens()           # tokens per summary (Llama tokenizer): histogram, average, max
prepare.cutoff_report(counts, CUTOFF)     # % of summaries a cutoff would shorten + a suggestion (~5% cut)
prepare.build(CUTOFF)                     # prompts, price-leak check, examples, total-token plot -> training/llm/output/
prepare.publish()                         # push prompt + completion (3 splits) to <user>/amazon-price-predictor-finetune
```

Summaries average 70 tokens (max 111); the suggested cutoff of 85 shortens about 5% of them, and prompt + completion
stay under 103 tokens. No prompt contains its item's price: any mention is removed and the build fails if one remains.
`HF_FINETUNE_REPO=user/name` in `.env` changes the target repo.


## 14. Fine-tuning (QLoRA on free Google Colab)

`src/training/llm/qlora_colab.ipynb` fine-tunes `meta-llama/Llama-3.2-3B` on the prompts of section 13, publishes the
LoRA adapter and evaluates it on the test split with `hub.evaluate`. It runs on a Colab T4 GPU and needs the Colab
secret `HF_TOKEN` (a WRITE token with access to the gated model).

- 4-bit NF4 with double quantization; LoRA r=16, alpha=32, attention layers; 3 epochs, batch 32, max length 128
- Validation every 250 steps on 1,000 fixed items: the lowest loss is kept, training stops after 4 checks without improvement
- Checkpoints go to a private Hub repo: after a disconnect, run the notebook again from the top to continue
- `hub/publish_model.py` pushes the adapter to `<user>/Llama-3.2-3B-amazon-price-predictor` (private)
