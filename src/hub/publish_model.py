"""Push a fine-tuned LoRA adapter, its tokenizer and a model card to one Hugging Face model repo.

    publish_model(
        "best_adapter",                                     # folder written by model.save_pretrained(...)
        model_name="Llama-3.2-3B-amazon-price-predictor",   # repo <your username>/<this> ...
        repo_env="HF_MODEL_REPO",                           # ... unless this variable is set to user/name
        card_text=lambda repo_id: "...markdown...",
        card_metadata={"base_model": ..., "library_name": "peft"},
    )

Needs HF_TOKEN (a WRITE token) in .env or in the environment (Colab).
"""

from pathlib import Path

import yaml
from huggingface_hub import HfApi, ModelCard
from huggingface_hub.errors import HfHubHTTPError

from .publish import CardText, PublishError, repo_id, token

REQUIRED = ("adapter_config.json", "adapter_model.safetensors")


def publish_model(adapter_dir: str | Path, model_name: str, repo_env: str, card_text: CardText,
                  card_metadata: dict, private: bool = True) -> str:
    """Upload the adapter folder and a model card; returns the repo id (user/name), ready for PeftModel."""
    folder = Path(adapter_dir)
    missing = [f for f in REQUIRED if not (folder / f).exists()]
    if missing:
        raise PublishError(f"{folder} is not a saved adapter: missing {', '.join(missing)}")

    hf_token = token()
    repo = repo_id(model_name, repo_env, hf_token)
    api = HfApi(token=hf_token)
    header = yaml.safe_dump(card_metadata, sort_keys=False, allow_unicode=True)
    try:
        api.create_repo(repo, repo_type="model", private=private, exist_ok=True)
        api.upload_folder(repo_id=repo, folder_path=folder, ignore_patterns=["README.md"],
                          commit_message="Upload fine-tuned adapter")
        ModelCard(f"---\n{header}---\n\n{card_text(repo)}").push_to_hub(repo, token=hf_token)
    except HfHubHTTPError as exc:
        raise PublishError(f"Hugging Face refused the upload (a READ-only token gives 403): {exc}") from None
    print(f"✅ model published: https://huggingface.co/{repo}")
    return repo
