"""Push any set of DatasetDicts to one Hugging Face dataset repo, plus a dataset card. Not tied to one pipeline.

Each pipeline builds its own datasets and card text, then calls:

    publish_datasets(
        {"full": DatasetDict(...), "lite": DatasetDict(...)},   # one config per key
        dataset_name="amazon-price-predictor",                  # repo <your username>/<this> ...
        repo_env="HF_DATASET_REPO",                             # ... unless .env sets this variable to user/name
        card_text=lambda repo_id: "...markdown...",             # README.md on the Hub
        card_metadata={"pretty_name": ...},                     # merged into the YAML header
    )

Needs HF_TOKEN (a WRITE token) in .env at the project root.
"""

import os
from collections.abc import Callable
from pathlib import Path

import yaml

from datasets import DatasetDict
from dotenv import load_dotenv
from huggingface_hub import DatasetCard, HfApi
from huggingface_hub.errors import HfHubHTTPError

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"

CardText = Callable[[str], str]                         # repo_id -> markdown body of the dataset card


class PublishError(Exception):
    """Publishing failed; the message says why and how to fix it."""


def token() -> str:
    """HF_TOKEN from .env (project root)."""
    load_dotenv(ENV_FILE)
    value = os.getenv("HF_TOKEN", "").strip()
    if not value:
        raise PublishError("HF_TOKEN is missing: add HF_TOKEN=hf_... (a WRITE token from https://huggingface.co/settings/tokens) to .env")
    return value


def repo_id(dataset_name: str, repo_env: str, hf_token: str, api: HfApi | None = None) -> str:
    """The repo set in .env as `repo_env` (user/name), else <your username>/<dataset_name>."""
    load_dotenv(ENV_FILE)
    repo = os.getenv(repo_env, "").strip()
    if repo:
        return repo
    try:
        username = (api or HfApi()).whoami(token=hf_token)["name"]
    except HfHubHTTPError as exc:
        raise PublishError(f"HF_TOKEN was rejected by Hugging Face ({exc}): check it in .env") from None
    return f"{username}/{dataset_name}"


def _push_card(repo: str, hf_token: str, card_text: CardText, card_metadata: dict) -> None:
    """Keep the YAML that push_to_hub wrote (configs, features, sizes), add card_metadata, replace the text."""
    card = DatasetCard.load(repo, repo_type="dataset", token=hf_token)
    meta = card.data.to_dict()
    meta.update(card_metadata)
    header = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True)
    card = DatasetCard(f"---\n{header}---\n\n{card_text(repo)}")
    card.push_to_hub(repo, repo_type="dataset", token=hf_token, commit_message="Update dataset card")


def publish_datasets(
    datasets: dict[str, DatasetDict],
    dataset_name: str,
    repo_env: str,
    card_text: CardText,
    card_metadata: dict,
    private: bool = True,
    default_config: str | None = None,
) -> str:
    """Push every config in `datasets` and the dataset card; returns the dataset URL. Prints ✅ / ❌ per step.

    default_config: the config load_dataset(repo) returns without a name (default: the first key).
    """
    default_config = default_config or next(iter(datasets))
    try:
        hf_token = token()
        repo = repo_id(dataset_name, repo_env, hf_token)
        print(f"✅ token ok, publishing to {repo} ({'private' if private else 'public'})")

        for name, ds in datasets.items():
            sizes = " / ".join(f"{len(ds[s]):,}" for s in ds)
            print(f"   pushing {name} ({sizes}) ...", flush=True)
            ds.push_to_hub(repo, config_name=name, set_default=(name == default_config), private=private,
                           token=hf_token, commit_message=f"Upload {name} splits")
            print(f"✅ {name} pushed")
        _push_card(repo, hf_token, card_text, card_metadata)
        print("✅ dataset card uploaded")
    except PublishError as exc:
        print(f"❌ {exc}")
        raise
    except HfHubHTTPError as exc:
        print(f"❌ Hugging Face refused the upload: {exc}\n   (a READ-only token gives 403: create a WRITE token)")
        raise PublishError(str(exc)) from None

    url = f"https://huggingface.co/datasets/{repo}"
    print(f"✅ done: {url}")
    return url


def publish_card(dataset_name: str, repo_env: str, card_text: CardText, card_metadata: dict) -> str:
    """Only (re)upload the dataset card, without pushing the data again. The data must already be on the Hub."""
    hf_token = token()
    repo = repo_id(dataset_name, repo_env, hf_token)
    _push_card(repo, hf_token, card_text, card_metadata)
    url = f"https://huggingface.co/datasets/{repo}"
    print(f"✅ dataset card updated: {url}")
    return url
