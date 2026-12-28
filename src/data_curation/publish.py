"""Push the splits saved by pipeline.run_pipeline to the Hugging Face Hub. Run it separately, after the pipeline.

Needs in .env (project root):
    HF_TOKEN=hf_...                  # a token with WRITE access
    HF_DATASET_REPO=user/name        # optional; default <your username>/config.HF_DATASET_NAME

One dataset repo, two configs:
    "full" -> train / validation / test
    "lite" -> train / validation / test   (the lite_* files)
plus a dataset card (README.md on the Hub) built from dataset_card.md with statistics from the data.
"""

import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from datasets import Dataset, DatasetDict, Features, Value
from dotenv import load_dotenv
from huggingface_hub import DatasetCard, HfApi
from huggingface_hub.errors import HfHubHTTPError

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


class PublishError(Exception):
    """Publishing failed; the message says why and how to fix it."""


def _token() -> str:
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    token = os.getenv("HF_TOKEN", "").strip()
    if not token:
        raise PublishError("HF_TOKEN is missing: add HF_TOKEN=hf_... (a WRITE token from https://huggingface.co/settings/tokens) to .env")
    return token


def _repo_id(api: HfApi, token: str) -> str:
    repo = os.getenv("HF_DATASET_REPO", "").strip()
    if repo:
        return repo
    try:
        username = api.whoami(token=token)["name"]
    except HfHubHTTPError as exc:
        raise PublishError(f"HF_TOKEN was rejected by Hugging Face ({exc}): check it in .env") from None
    return f"{username}/{config.HF_DATASET_NAME}"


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


def _push_card(repo_id: str, token: str, datasets: dict[str, DatasetDict]) -> None:
    """Keep the YAML that push_to_hub wrote (configs, features, sizes), add CARD_METADATA, replace the text."""
    card = DatasetCard.load(repo_id, repo_type="dataset", token=token)
    meta = card.data.to_dict()
    meta.update(CARD_METADATA)
    card = DatasetCard(f"---\n{_yaml(meta)}---\n\n{build_card_text(datasets, repo_id)}")
    card.push_to_hub(repo_id, repo_type="dataset", token=token, commit_message="Update dataset card")


def _yaml(meta: dict) -> str:
    return yaml.safe_dump(meta, sort_keys=False, allow_unicode=True)


def publish_card(output_dir: Path = config.OUTPUT_DIR) -> str:
    """Only (re)upload the dataset card, without pushing the data again. The data must already be on the Hub."""
    token = _token()
    repo_id = _repo_id(HfApi(), token)
    _push_card(repo_id, token, build_datasets(output_dir))
    print(f"✅ dataset card updated: https://huggingface.co/datasets/{repo_id}")
    return f"https://huggingface.co/datasets/{repo_id}"


def publish(output_dir: Path = config.OUTPUT_DIR, private: bool = config.HF_PRIVATE) -> str:
    """Push the "full" and "lite" configs to the Hub; returns the dataset URL. Prints ✅ / ❌ per step."""
    try:
        token = _token()
        api = HfApi()
        repo_id = _repo_id(api, token)
        print(f"✅ token ok, publishing to {repo_id} ({'private' if private else 'public'})")

        datasets = build_datasets(output_dir)
        for name, ds in datasets.items():
            sizes = " / ".join(f"{len(ds[s]):,}" for s in ds)
            print(f"   pushing {name} ({sizes}) ...", flush=True)
            ds.push_to_hub(repo_id, config_name=name, set_default=(name == "full"), private=private, token=token,
                           commit_message=f"Upload {name} splits")
            print(f"✅ {name} pushed")
        _push_card(repo_id, token, datasets)
        print("✅ dataset card uploaded")
    except FileNotFoundError as exc:
        print(f"❌ {exc}")
        raise PublishError(str(exc)) from None
    except PublishError as exc:
        print(f"❌ {exc}")
        raise
    except HfHubHTTPError as exc:
        print(f"❌ Hugging Face refused the upload: {exc}\n   (a READ-only token gives 403: create a WRITE token)")
        raise PublishError(str(exc)) from None

    url = f"https://huggingface.co/datasets/{repo_id}"
    print(f"✅ done: {url}")
    return url
