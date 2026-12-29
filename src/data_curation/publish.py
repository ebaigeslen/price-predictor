"""Push the splits saved by pipeline.run_pipeline to the Hugging Face Hub. Run it separately, after the pipeline.

Needs in .env (project root):
    HF_TOKEN=hf_...                  # a token with WRITE access
    HF_DATASET_REPO=user/name        # optional; default <your username>/config.HF_DATASET_NAME

One dataset repo, two configs:
    "full" -> train / validation / test
    "lite" -> train / validation / test   (the lite_* files)
plus a dataset card (README.md on the Hub) built from dataset_card.md with statistics from the data.
The Hub upload itself is the shared hub.publish_datasets (also used by data_preprocess.publish).
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from datasets import Dataset, DatasetDict, Features, Value

import hub
from hub import PublishError  # noqa: F401  (re-exported: `from data_curation.publish import PublishError`)

from . import config
from .pipeline import load_splits

FEATURES = Features({
    "title": Value("string"),
    "category": Value("string"),
    "price": Value("float64"),
    "text": Value("string"),
    "weight_lbs": Value("float64"),                     # empty (None) when unknown
})


CARD_TEMPLATE = Path(__file__).parent / "dataset_card.md"
CARD_METADATA = {                                       # Hub metadata, merged into the YAML push_to_hub writes
    "pretty_name": "Amazon Price Predictor",
    "language": ["en"],
    "license": "other",
    "license_name": "amazon-reviews-2023",
    "license_link": "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023",
    "task_categories": ["tabular-regression", "text-generation"],
    "tags": ["amazon", "price-prediction", "regression", "e-commerce", "product-descriptions"],
    "size_categories": ["10K<n<100K"],
    "source_datasets": ["McAuley-Lab/Amazon-Reviews-2023"],
}


def build_datasets(output_dir: Path = config.OUTPUT_DIR) -> dict[str, DatasetDict]:
    """Turn the saved splits into {"full": DatasetDict, "lite": DatasetDict}, without pushing."""
    splits = load_splits(output_dir)

    def to_dataset(products):
        return Dataset.from_list([p.model_dump() for p in products], features=FEATURES)

    return {
        "full": DatasetDict({name: to_dataset(splits[name]) for name in ("train", "validation", "test")}),
        "lite": DatasetDict({name: to_dataset(splits[f"lite_{name}"]) for name in ("train", "validation", "test")}),
    }


def build_card_text(datasets: dict[str, DatasetDict], repo_id: str) -> str:
    """Fill dataset_card.md with the repo id, split sizes and statistics of the full config."""
    full = datasets["full"]
    rows = [r for split in full.values() for r in split]
    prices = np.array([r["price"] for r in rows])
    lengths = np.array([len(r["text"]) for r in rows])
    categories = Counter(r["category"] for r in rows)
    example = dict(full["test"][0])
    example["text"] = example["text"][:300] + " ..."
    return CARD_TEMPLATE.read_text(encoding="utf-8").format(
        repo_id=repo_id,
        config_table="\n".join(
            f"| `{name}`{' (default)' if name == 'full' else ''} | "
            + " | ".join(f"{len(ds[s]):,}" for s in ("train", "validation", "test")) + " |"
            for name, ds in datasets.items()
        ),
        category_table="\n".join(f"| {c} | {n:,} |" for c, n in categories.most_common()),
        example=json.dumps(example, indent=2, ensure_ascii=False),
        total=len(rows), n_categories=len(categories),
        price_min=prices.min(), price_median=np.median(prices), price_mean=prices.mean(), price_max=prices.max(),
        under_50=np.mean(prices < 50), over_200=np.mean(prices > 200),
        len_median=np.median(lengths), len_mean=lengths.mean(),
        weight_missing=np.mean([r["weight_lbs"] is None for r in rows]),
        min_chars=config.MIN_CHARS, max_chars=config.MAX_CHARS_TOTAL, max_field=config.MAX_CHARS_PER_FIELD,
        min_price=config.MIN_PRICE, max_price=config.MAX_PRICE, removed_keys=", ".join(config.REMOVE_DETAIL_KEYS),
        sample_size=config.SAMPLE_SIZE, price_flatten=config.PRICE_FLATTEN, length_flatten=config.LENGTH_FLATTEN,
        seed=config.SEED,
    )


def publish_card(output_dir: Path = config.OUTPUT_DIR) -> str:
    """Only (re)upload the dataset card, without pushing the data again. The data must already be on the Hub."""
    datasets = build_datasets(output_dir)
    return hub.publish_card(config.HF_DATASET_NAME, "HF_DATASET_REPO",
                            lambda repo_id: build_card_text(datasets, repo_id), CARD_METADATA)


def publish(output_dir: Path = config.OUTPUT_DIR, private: bool = config.HF_PRIVATE) -> str:
    """Push the "full" and "lite" configs to the Hub; returns the dataset URL. Prints ✅ / ❌ per step."""
    try:
        datasets = build_datasets(output_dir)
    except FileNotFoundError as exc:
        print(f"❌ {exc}")
        raise PublishError(str(exc)) from None
    return hub.publish_datasets(datasets, config.HF_DATASET_NAME, "HF_DATASET_REPO",
                                lambda repo_id: build_card_text(datasets, repo_id), CARD_METADATA,
                                private=private, default_config="full")
