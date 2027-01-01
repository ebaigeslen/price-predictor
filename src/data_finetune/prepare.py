"""Prepare the pre-processed summaries for QLoRA fine-tuning of meta-llama/Llama-3.2-3B. Data only, no training.

Input:  data_preprocess/output/{train,validation,test}.jsonl (the LLM summary is each item's "text").
Output: data_finetune/output/{train,validation,test}.jsonl with only two fields:

    prompt:      "What does this cost to the nearest dollar?\\n\\n<summary>\\n\\nPrice is $"
    completion:  "90.00"   (train / validation: rounded to the nearest dollar; test: the real price, e.g. "89.99")

Steps, one notebook cell each:

    from data_finetune import prepare

    counts = prepare.count_tokens()           # 1. tokens per summary: histogram, average, maximum
    prepare.cutoff_report(counts, CUTOFF)     # 2. % of items a CUTOFF would shorten + a suggestion (~5% cut)
    prepare.build(CUTOFF)                     # 3-6. prompt / completion, price-leak check, examples, total-token plot
    prepare.publish()                         # 7. only after you approve: push the three splits to the Hub

Needs HF_TOKEN in .env (with access to the gated Llama 3.2 repo; a WRITE token for publish).
"""

import json
import math
import re
from functools import cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from datasets import Dataset, DatasetDict, Features, Value
from transformers import AutoTokenizer

import hub
from data_preprocess import config as preprocess
from data_preprocess.pipeline import load_splits

BASE_MODEL = "meta-llama/Llama-3.2-3B"
SPLITS = ("train", "validation", "test")
ROUNDED = ("train", "validation")                   # completion rounded to the nearest dollar; test keeps the real price
TARGET_CUT = 0.05                                   # suggest_cutoff: shorten about 5% of the summaries

QUESTION = "What does this cost to the nearest dollar?"
ANSWER_PREFIX = "Price is $"

OUTPUT_DIR = Path(__file__).parent / "output"
FEATURES = Features({"prompt": Value("string"), "completion": Value("string")})

HF_DATASET_NAME = "amazon-price-predictor-finetune"     # <your username>/<this> unless .env sets HF_FINETUNE_REPO
HF_REPO_ENV = "HF_FINETUNE_REPO"
HF_PRIVATE = True


# --- Tokenizer and data --------------------------------------------------------------------------

@cache
def tokenizer():
    """The Llama 3.2 tokenizer (gated model: HF_TOKEN must have access to it)."""
    return AutoTokenizer.from_pretrained(BASE_MODEL, token=hub.token())


def load_items() -> dict[str, list[dict]]:
    """{split: items} from data_preprocess/output/; each item has the summary ("text") and the "price"."""
    splits = load_splits(preprocess.FINAL_DIR)
    return {s: splits[s] for s in SPLITS}


def _lengths(texts: list[str], special_tokens: bool = False) -> np.ndarray:
    return np.array([len(ids) for ids in tokenizer()(texts, add_special_tokens=special_tokens).input_ids])


# --- 1. Tokens per summary ---------------------------------------------------------------------------

def count_tokens(items: dict[str, list[dict]] | None = None) -> dict[str, np.ndarray]:
    """Tokens in each summary (no BOS), per split. Prints the average and maximum, plots a histogram."""
    items = items or load_items()
    counts = {s: _lengths([i["text"] for i in items[s]]) for s in SPLITS}
    for s, n in counts.items():
        print(f"{s:<10} {len(n):>6,} summaries | average {n.mean():.1f} tokens | max {n.max()}")
    _histogram(counts, "Tokens per summary", "tokens in the summary")
    return counts


def _histogram(counts: dict[str, np.ndarray], title: str, xlabel: str, line: int | None = None) -> None:
    every = np.concatenate(list(counts.values()))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(every, bins=range(every.min(), every.max() + 2), color="#3b6fb6", alpha=0.85)
    if line is not None:
        ax.axvline(line, color="#d43c3c", ls="--", lw=1.5, label=f"cutoff {line}")
        ax.legend()
    ax.set(title=f"{title}  (all splits, n={len(every):,}, average {every.mean():.1f}, max {every.max()})",
           xlabel=xlabel, ylabel="items")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


# --- 2. CUTOFF -----------------------------------------------------------------------------------

def suggest_cutoff(counts: dict[str, np.ndarray], target: float = TARGET_CUT) -> int:
    """The smallest cutoff that shortens at most `target` of the train summaries."""
    train = counts["train"]
    for cutoff in range(int(train.min()), int(train.max()) + 1):
        if (train > cutoff).mean() <= target:
            return cutoff
    return int(train.max())


def cutoff_report(counts: dict[str, np.ndarray], cutoff: int | None = None) -> int:
    """Print the % of summaries `cutoff` would shorten per split, and the suggested cutoff. Returns the suggestion."""
    suggested = suggest_cutoff(counts)
    for name, value in ([("your cutoff", cutoff)] if cutoff else []) + [("suggested", suggested)]:
        cut = " | ".join(f"{s} {(counts[s] > value).mean():.1%}" for s in SPLITS)
        print(f"{name:<12} {value:>4} tokens -> shortens {cut}")
    print(f"suggested CUTOFF = {suggested}: shortens about {TARGET_CUT:.0%} of train, the rest stay whole")
    return suggested


def shorten(summary: str, cutoff: int) -> str:
    """The summary cut to its first `cutoff` tokens; unchanged when it is not longer than that."""
    ids = tokenizer()(summary, add_special_tokens=False).input_ids
    if len(ids) <= cutoff:
        return summary
    return tokenizer().decode(ids[:cutoff]).rstrip()


# --- 3-5. Prompt / completion ------------------------------------------------------------------

def round_dollars(price: float) -> int:
    """Nearest dollar, halves up (Python's round() would send 2.50 to 2)."""
    return math.floor(price + 0.5)


def completion(price: float, split: str) -> str:
    return f"{round_dollars(price)}.00" if split in ROUNDED else f"{price:.2f}"


def prompt(summary: str) -> str:
    return f"{QUESTION}\n\n{summary}\n\n{ANSWER_PREFIX}"


def _price_patterns(price: float) -> list[re.Pattern]:
    """Ways the real price can appear in text: 89.99, $89.99, $90, $ 89, 89 dollars, 90 USD."""
    cents = re.escape(f"{price:.2f}")
    whole = "|".join(sorted({str(int(price)), str(round_dollars(price))}))
    return [                                        # the $ forms first, so redacting leaves no bare "$"
        re.compile(rf"\$\s*(?:{cents}|(?:{whole})(?!\.?\d))(?!\d)"),
        re.compile(rf"(?<![\d.]){cents}(?!\d)"),
        re.compile(rf"(?<![\d.])(?:{whole})(?:\.\d+)?\s*(?:dollars?|usd)\b", re.IGNORECASE),
    ]


def leaks_price(text: str, price: float) -> bool:
    return any(p.search(text) for p in _price_patterns(price))


def redact_price(summary: str, price: float) -> str:
    """Remove every mention of the real price from the summary."""
    for p in _price_patterns(price):
        summary = p.sub("", summary)
    return re.sub(r"[ \t]{2,}", " ", summary)


def to_record(item: dict, split: str, cutoff: int) -> tuple[dict, bool]:
    """({"prompt", "completion"}, whether a price had to be removed from the summary)."""
    summary, price = item["text"], float(item["price"])
    redacted = leaks_price(summary, price)
    if redacted:
        summary = redact_price(summary, price)
    record = {"prompt": prompt(shorten(summary, cutoff)), "completion": completion(price, split)}
    if leaks_price(record["prompt"], price):
        raise ValueError(f"the prompt still contains its price {price}: {record['prompt']!r}")
    return record, redacted


# --- 3-6. Build ----------------------------------------------------------------------------------

def build(cutoff: int, items: dict[str, list[dict]] | None = None, save: bool = True) -> dict[str, list[dict]]:
    """Prompt / completion for every item, checked for price leaks, with one example per split and the
    total-token plot. Saves to data_finetune/output/ (publish reads it from there)."""
    items = items or load_items()
    records = {}
    for s in SPLITS:
        built = [to_record(item, s, cutoff) for item in items[s]]
        records[s] = [r for r, _ in built]
        redacted = sum(flag for _, flag in built)
        shortened = sum(not r["prompt"].endswith(f"{item['text']}\n\n{ANSWER_PREFIX}")
                        for r, item in zip(records[s], items[s]))
        print(f"{s:<10} {len(records[s]):>6,} items | {shortened:,} summaries shortened to {cutoff} tokens | "
              f"price removed from {redacted:,} summaries")
    print("✅ no prompt contains its item's real price")

    for s in ("train", "test"):
        example = records[s][0]
        print(f"\n--- {s} example (real price ${float(items[s][0]['price']):.2f}) ---")
        print(f"prompt:\n{example['prompt']}\ncompletion: {example['completion']!r}")

    totals = {s: _lengths([r["prompt"] + r["completion"] for r in records[s]], special_tokens=True) for s in SPLITS}
    for s, n in totals.items():
        print(f"{s:<10} prompt + completion: average {n.mean():.1f} tokens | max {n.max()} (incl. BOS)")
    _histogram(totals, "Tokens per prompt + completion", "tokens (prompt + completion, incl. BOS)")

    if save:
        OUTPUT_DIR.mkdir(exist_ok=True)
        for s in SPLITS:
            with (OUTPUT_DIR / f"{s}.jsonl").open("w", encoding="utf-8") as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records[s])
        print(f"✅ saved to {OUTPUT_DIR}")
    return records


# --- 7. Publish (after approval) ---------------------------------------------------------------

def load_records() -> dict[str, list[dict]]:
    """The splits saved by build()."""
    missing = [s for s in SPLITS if not (OUTPUT_DIR / f"{s}.jsonl").exists()]
    if missing:
        raise FileNotFoundError(f"missing {', '.join(missing)} in {OUTPUT_DIR}: run build(CUTOFF) first")
    return {s: [json.loads(line) for line in (OUTPUT_DIR / f"{s}.jsonl").open(encoding="utf-8") if line.strip()]
            for s in SPLITS}


def _card_text(data: DatasetDict, repo_id: str) -> str:
    sizes = " / ".join(f"{len(data[s]):,}" for s in SPLITS)
    return (
        f"# Amazon Price Predictor (fine-tuning prompts)\n\n"
        f"Prompt / completion pairs for fine-tuning `{BASE_MODEL}` to predict a product's price from its summary. "
        f"Built from the pre-processed summaries (`{preprocess.HF_DATASET_NAME}`).\n\n"
        f"- Splits (train / validation / test): {sizes}\n"
        f"- `prompt`: \"{QUESTION}\", the summary (shortened to a token cutoff), then \"{ANSWER_PREFIX}\"\n"
        f"- `completion`: train and validation are rounded to the nearest dollar (\"90.00\"); test keeps the real price\n"
        f"- No prompt contains its item's price.\n\n"
        f"```python\nfrom datasets import load_dataset\ndata = load_dataset(\"{repo_id}\")\n```\n"
    )


def publish(private: bool = HF_PRIVATE) -> str:
    """Push train / validation / test (prompt and completion only) to the Hub; returns the dataset URL."""
    records = load_records()
    data = DatasetDict({s: Dataset.from_list(records[s], features=FEATURES) for s in SPLITS})
    return hub.publish_datasets(
        {"default": data}, HF_DATASET_NAME, HF_REPO_ENV, lambda repo_id: _card_text(data, repo_id),
        {"pretty_name": "Amazon Price Predictor (fine-tuning prompts)", "language": ["en"],
         "task_categories": ["text-generation"], "tags": ["amazon", "price-prediction", "fine-tuning"]},
        private=private,
    )
