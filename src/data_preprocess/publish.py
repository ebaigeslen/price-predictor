"""Push the splits saved by pipeline.run_pipeline to the Hugging Face Hub. Run it separately, after the pipeline.

Needs in .env (project root):
    HF_TOKEN=hf_...                       # a token with WRITE access
    HF_PREPROCESSED_REPO=user/name        # optional; default <your username>/config.HF_DATASET_NAME

One dataset repo, two configs ("full" and "lite", each train / validation / test) and a dataset card built
from dataset_card.md. The upload is the shared hub.publish_datasets, the same one data_curation.publish uses.
"""

import json
import textwrap
from collections import Counter
from pathlib import Path

import numpy as np

from datasets import Dataset, DatasetDict, Features, Value

import hub
from hub import PublishError

from . import config
from .pipeline import load_splits

FEATURES = Features({
    "title": Value("string"),
    "category": Value("string"),
    "brand": Value("string"),
    "description": Value("string"),
    "details": Value("string"),
    "text": Value("string"),
    "price": Value("float64"),
})

CARD_TEMPLATE = Path(__file__).parent / "dataset_card.md"
CARD_METADATA = {
    "pretty_name": "Amazon Price Predictor (pre-processed)",
    "language": ["en"],
    "license": "other",
    "license_name": "amazon-reviews-2023",
    "license_link": "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023",
    "task_categories": ["tabular-regression", "text-generation"],
    "tags": ["amazon", "price-prediction", "regression", "e-commerce", "llm-summaries"],
    "size_categories": ["10K<n<100K"],
    "source_datasets": [config.HF_DATASET],
}


def build_datasets(output_dir: Path = config.FINAL_DIR) -> dict[str, DatasetDict]:
    """Turn the saved splits into {"full": DatasetDict, "lite": DatasetDict}, without pushing."""
    splits = load_splits(output_dir)

    def to_dataset(records):
        return Dataset.from_list([{k: r[k] for k in FEATURES} for r in records], features=FEATURES)

    return {
        "full": DatasetDict({s: to_dataset(splits[s]) for s in config.SPLITS}),
        "lite": DatasetDict({s: to_dataset(splits[f"lite_{s}"]) for s in config.SPLITS}),
    }


def build_card_text(datasets: dict[str, DatasetDict], repo_id: str) -> str:
    """Fill dataset_card.md with the repo id, split sizes and statistics of the full config."""
    full = datasets["full"]
    rows = [r for split in full.values() for r in split]
    prices = np.array([r["price"] for r in rows])
    lengths = np.array([len(r["text"]) for r in rows])
    categories = Counter(r["category"] for r in rows)
    brands = Counter(r["brand"] for r in rows)
    return CARD_TEMPLATE.read_text(encoding="utf-8").format(
        repo_id=repo_id,
        source=config.HF_DATASET,
        model=config.OPENAI_MODEL,
        system_prompt=textwrap.indent(config.SYSTEM_PROMPT, "   "),
        config_table="\n".join(
            f"| `{name}`{' (default)' if name == 'full' else ''} | "
            + " | ".join(f"{len(ds[s]):,}" for s in config.SPLITS) + " |"
            for name, ds in datasets.items()
        ),
        example=json.dumps(dict(full["test"][0]), indent=2, ensure_ascii=False),
        total=len(rows), n_categories=len(categories), n_brands=len(brands),
        generic=brands.get("Generic", 0) / len(rows),
        top_categories=", ".join(f"{c} ({n:,})" for c, n in categories.most_common(5)),
        price_min=prices.min(), price_median=np.median(prices), price_mean=prices.mean(), price_max=prices.max(),
        len_median=np.median(lengths), len_mean=lengths.mean(),
        max_chars=", ".join(f"{f} {n}" for f, n in config.MAX_FIELD_CHARS.items()),
        min_kept=config.MIN_KEPT,
    )


def publish_card(output_dir: Path = config.FINAL_DIR) -> str:
    """Only (re)upload the dataset card, without pushing the data again. The data must already be on the Hub."""
    datasets = build_datasets(output_dir)
    return hub.publish_card(config.HF_DATASET_NAME, config.HF_REPO_ENV,
                            lambda repo_id: build_card_text(datasets, repo_id), CARD_METADATA)


def publish(output_dir: Path = config.FINAL_DIR, private: bool = config.HF_PRIVATE) -> str:
    """Push the "full" and "lite" configs to the Hub; returns the dataset URL. Prints ✅ / ❌ per step."""
    try:
        datasets = build_datasets(output_dir)
    except FileNotFoundError as exc:
        print(f"❌ {exc}")
        raise PublishError(str(exc)) from None
    return hub.publish_datasets(datasets, config.HF_DATASET_NAME, config.HF_REPO_ENV,
                                lambda repo_id: build_card_text(datasets, repo_id), CARD_METADATA,
                                private=private, default_config="full")
