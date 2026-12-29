"""Use a ready-made pre-processed dataset for training instead of waiting for our own batches.

ed-donner/items_full (on the Hugging Face Hub) is the OUTPUT of the same kind of pipeline as ours:
820,000 Amazon products (train 800,000 / validation 10,000 / test 10,000) whose `summary` is already
in our format (Title / Category / Brand / Description / Details) and `price` is the target. Its input
columns (`full`, `prompt`, `id`) are empty, so only the output is used here:

    our batch pipeline                       ed-donner/items_full
    -------------------------------------    -------------------------------
    input   batch/input/*.jsonl (item text)  (not included)
    output  batch/output/*.jsonl (LLM text)  summary
    clean   batch/clean/<split>.jsonl        load_reference() -> same columns as clean()

load_reference() runs every summary through our own parser (clean.parse), so the records have exactly
the columns clean() writes (title, category, brand, description, details, text, price) and pass
validate.validate_records(). Anyone who forks the project can train on it without paying for batches.
"""

from collections import Counter

from datasets import DatasetDict, load_dataset
from pydantic import BaseModel

from . import config
from .clean import parse, to_text

REFERENCE_DATASET = "ed-donner/items_full"                    # 800,000 / 10,000 / 10,000
REFERENCE_DATASET_LITE = "ed-donner/items_lite"               # 20,000 / 1,000 / 1,000
COLUMNS = [f.lower() for f in config.FIELDS] + ["text", "price"]


class Item(BaseModel):
    """One pre-processed product, same columns as clean() writes. Works with the course snippet:

        dataset = f"{username}/items_lite" if LITE_MODE else f"{username}/items_full"
        train, val, test = Item.from_hub(dataset)
    """

    title: str
    category: str
    brand: str
    description: str
    details: str
    text: str                                                 # the 5 fields in the fixed format
    price: float

    @property
    def summary(self) -> str:
        """The name the course code uses for the formatted text."""
        return self.text

    @classmethod
    def from_hub(cls, dataset: str = REFERENCE_DATASET) -> tuple[list["Item"], list["Item"], list["Item"]]:
        """(train, validation, test) lists of Items from an ed-donner/items_* dataset, parsed and cleaned our way."""
        converted = load_reference(dataset)
        return tuple([cls(**row) for row in converted[split]] for split in config.SPLITS)


def _convert(batch: dict) -> dict:
    out = {c: [] for c in COLUMNS + ["reject"]}
    for summary, price in zip(batch["summary"], batch["price"]):
        fields, reason = parse(summary)
        for f in config.FIELDS:
            out[f.lower()].append(fields[f] if fields else "")
        out["text"].append(to_text(fields) if fields else "")
        out["price"].append(float(price) if price is not None else 0.0)
        out["reject"].append(reason or ("no price" if not price or price <= 0 else ""))
    return out


def load_reference(dataset: str = REFERENCE_DATASET, num_proc: int | None = 4) -> DatasetDict:
    """Load ed-donner/items_full and convert it to our clean format; drops the rows our parser rejects.

    Returns a DatasetDict (train / validation / test). Converted data is cached by `datasets`, so a second
    call is fast.
    """
    raw = load_dataset(dataset)
    converted = raw.map(_convert, batched=True, remove_columns=raw["train"].column_names, num_proc=num_proc,
                        desc="parsing summaries")
    for split, ds in converted.items():
        reasons = Counter(r for r in ds["reject"] if r)
        print(f"{split}: {len(ds):,} rows, kept {len(ds) - sum(reasons.values()):,}"
              + "".join(f" | dropped {n:,}: {r}" for r, n in reasons.most_common(3)))
    return converted.filter(lambda r: not r["reject"], num_proc=num_proc).select_columns(COLUMNS)
