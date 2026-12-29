"""Turn the raw LLM results in batch/output/ into clean, structured records in batch/clean/<split>.jsonl.

What is removed or fixed:
  - the batch index / custom_id (only used to join each result back to its price and split)
  - failed requests and answers that do not follow the 5-field format (missing, empty or repeated fields,
    placeholder values such as "N/A" / "Unknown", fields far too long)
  - free text around the fields ("Here is the summary:", notes at the end)
  - markdown and list markers ("**Title:**", "- Brand:"), surrounding quotes, extra spaces
  - part / model numbers and prices the LLM copied in anyway (a price in the text would leak the answer)
An unknown brand becomes "Generic", as the system prompt asks.
"""

import json
import re
import unicodedata
from collections import Counter

from . import config
from .batch import content_of, load_output

FIELD_LINE = re.compile(r"^\W*(" + "|".join(config.FIELDS) + r")\W*:\s*(.*)$", re.IGNORECASE)
PRICE = re.compile(r"(?:[$£€]\s?\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s?(?:USD|dollars?)\b)", re.IGNORECASE)
ASCII_PUNCTUATION = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
                                   "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})
PART_NUMBER = re.compile(r"\b(?=[A-Z0-9-]*\d)(?=[A-Z0-9-]*[A-Z])[A-Z0-9]+(?:-[A-Z0-9]+)*\b")   # e.g. WH-1000XM4, B07XJ8C8F5


def is_part_number(token: str) -> bool:
    """Letters and digits mixed, at least 6 characters and 3 digits: WH-1000XM4 yes; 4K, 32GB, USB3, 1080p no."""
    return len(token) >= 6 and sum(c.isdigit() for c in token) >= 3 and any(c.isalpha() for c in token)


def strip_noise(value: str) -> str:
    """Remove prices and part numbers, markdown and quotes; tidy the spaces and punctuation left behind."""
    value = unicodedata.normalize("NFKC", value).translate(ASCII_PUNCTUATION)   # narrow spaces, non-breaking hyphens
    value = PRICE.sub("", value)
    value = PART_NUMBER.sub(lambda m: "" if is_part_number(m.group()) else m.group(), value)
    value = value.replace("**", "").replace("__", "").strip().strip("\"'`").strip()
    value = re.sub(r"\(\s*\)|\[\s*\]", "", value)                      # empty brackets left by removed numbers
    value = re.sub(r"\s+([,.;:])", r"\1", value)
    value = re.sub(r"\s{2,}", " ", value)
    return value.strip(" ,;-")


def parse(content: str | None) -> tuple[dict | None, str]:
    """Read the 5 fields from one LLM answer. Returns (fields, "") or (None, reason it was rejected)."""
    if not content or not content.strip():
        return None, "empty answer"
    fields = {}
    for line in content.strip().splitlines():
        if not line.strip():
            continue
        match = FIELD_LINE.match(line.strip())
        if not match:                                                   # "Here is the summary:", notes: dropped
            continue
        key = match.group(1).title()
        if key in fields:
            return None, f"{key} repeated"
        fields[key] = strip_noise(match.group(2))
    missing = [f for f in config.FIELDS if f not in fields]
    if missing:
        return None, f"missing {missing[0]}"
    if fields["Brand"].lower() in config.PLACEHOLDERS:
        fields["Brand"] = "Generic"
    for f in config.FIELDS:
        if fields[f].lower() in config.PLACEHOLDERS:
            return None, f"{f} empty or placeholder"
        if len(fields[f]) > config.MAX_FIELD_CHARS[f]:
            return None, f"{f} too long"
    return {f: fields[f] for f in config.FIELDS}, ""


def to_text(fields: dict) -> str:
    """The fields back in the fixed format: 'Title: ...\\nCategory: ...\\n...'."""
    return "\n".join(f"{f}: {fields[f]}" for f in config.FIELDS)


def clean() -> dict[str, list[dict]]:
    """Clean every result in batch/output/ and write batch/clean/<split>.jsonl. Returns {split: records}."""
    items = {}
    with config.ITEMS_FILE.open(encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            items[str(item["id"])] = item

    rows = load_output()
    if not rows:
        raise FileNotFoundError(f"no results in {config.OUTPUT_DIR}: run batch_run() and batch_fetch() first")

    out = {split: [] for split in config.SPLITS}
    rejected, seen = Counter(), set()
    for row in rows:
        item_id = row.get("custom_id")
        if item_id not in items or item_id in seen:
            rejected["unknown or duplicate id"] += 1
            continue
        seen.add(item_id)
        fields, reason = parse(content_of(row))
        if fields is None:
            rejected[reason if content_of(row) is not None else "request failed"] += 1
            continue
        item = items[item_id]
        out[item["split"]].append((item["id"], {                        # id only to sort; not written
            **{f.lower(): fields[f] for f in config.FIELDS},
            "text": to_text(fields),
            "price": item["price"],
        }))
    # back in curated order (OpenAI does not keep it), so the first records of a split are still its stratified sample
    out = {split: [record for _, record in sorted(pairs, key=lambda pair: pair[0])] for split, pairs in out.items()}

    config.CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    for split, records in out.items():
        with (config.CLEAN_DIR / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    kept = sum(len(r) for r in out.values())
    print(f"{kept:,} of {len(rows):,} results kept ({kept / len(rows):.1%}), written to {config.CLEAN_DIR}: "
          + ", ".join(f"{s} {len(r):,}" for s, r in out.items()))
    print(f"{len(items) - len(seen):,} items have no result yet")
    for reason, n in rejected.most_common():
        print(f"  dropped {n:,}: {reason}")
    return out


def load_clean() -> dict[str, list[dict]]:
    """The cleaned records, {split: [record, ...]}."""
    return {
        split: [json.loads(line) for line in (config.CLEAN_DIR / f"{split}.jsonl").open(encoding="utf-8")]
        for split in config.SPLITS
    }
