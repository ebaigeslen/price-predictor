"""Check the pre-processed data: raw LLM results (how many follow the format) and the cleaned records (all must).

    validate()        # prints a report; raises ValidationError if a cleaned record breaks a rule
"""

import json
from collections import Counter

from . import config
from .batch import content_of, load_output
from .clean import PART_NUMBER, PRICE, is_part_number, load_clean, parse, to_text

KEYS = [f.lower() for f in config.FIELDS] + ["text", "price"]


class ValidationError(Exception):
    """A cleaned record does not follow the structured format; the message lists the problems."""


def record_problems(record: dict) -> list[str]:
    """Every rule one cleaned record breaks (empty list = valid)."""
    problems = []
    if set(record) != set(KEYS):
        return [f"columns {sorted(record)} != {sorted(KEYS)}"]
    for f in config.FIELDS:
        value = record[f.lower()]
        if not isinstance(value, str) or not value.strip():
            problems.append(f"{f} missing")
        elif value.strip().lower() in config.PLACEHOLDERS:
            problems.append(f"{f} placeholder '{value}'")
        elif len(value) > config.MAX_FIELD_CHARS[f]:
            problems.append(f"{f} too long")
        elif "\n" in value:
            problems.append(f"{f} has a line break")
        elif PRICE.search(value):
            problems.append(f"{f} contains a price")
        elif any(is_part_number(m.group()) for m in PART_NUMBER.finditer(value)):
            problems.append(f"{f} contains a part number")
    if not problems and record["text"] != to_text({f: record[f.lower()] for f in config.FIELDS}):
        problems.append("text does not match the fields / format order")
    if not isinstance(record["price"], (int, float)) or not 0 < record["price"]:
        problems.append("price missing or not positive")
    return problems


def validate(raise_on_error: bool = True) -> dict:
    """Report on the raw results and check every cleaned record. Returns the counts."""
    rows = load_output()
    raw_ok = Counter()
    for row in rows:
        fields, reason = parse(content_of(row))
        raw_ok["ok" if fields else (reason if content_of(row) is not None else "request failed")] += 1
    n_items = sum(1 for _ in config.ITEMS_FILE.open(encoding="utf-8"))
    print(f"raw results: {len(rows):,} of {n_items:,} items | {raw_ok['ok']:,} follow the format ({raw_ok['ok'] / max(len(rows), 1):.1%})")
    for reason, n in raw_ok.most_common():
        if reason != "ok":
            print(f"  {n:,}: {reason}")

    report = validate_records(load_clean(), raise_on_error=raise_on_error)
    return {"raw": len(rows), "raw_ok": raw_ok["ok"], **report}


def validate_records(splits: dict, name: str = "clean records", raise_on_error: bool = True) -> dict:
    """Check every record of {split: records} (lists or Hugging Face datasets) against the structured format."""
    bad, problem_counts, texts = [], Counter(), Counter()
    for split, records in splits.items():
        for i, record in enumerate(records):
            texts[record.get("text")] += 1
            if problems := record_problems(dict(record)):
                bad.append((split, i, problems))
                problem_counts.update(problems)
    duplicates = sum(n - 1 for n in texts.values() if n > 1)
    total = sum(len(r) for r in splits.values())

    print(f"{name}: {total:,} (" + ", ".join(f"{s} {len(r):,}" for s, r in splits.items()) + f") | invalid {len(bad):,} | duplicate texts {duplicates:,}")
    for problem, n in problem_counts.most_common(10):
        print(f"  {n:,}: {problem}")
    if not bad:
        print(f"PASS: every record has Title, Category, Brand, Description, Details in order, no missing data")
    elif raise_on_error:
        examples = "\n".join(f"  {s}[{i}]: {', '.join(p)}" for s, i, p in bad[:5])
        raise ValidationError(f"{len(bad):,} records break the format, e.g.\n{examples}")
    return {"records": total, "invalid": len(bad), "duplicates": duplicates}


def validate_splits(splits: dict[str, list[dict]], curated_sizes: dict[str, int]) -> bool:
    """Checks on the final train / validation / test, after validate_records passed. Prints the ✅ / ❌ report.

    - prices inside the data curation range (the target must not have changed on the way)
    - no summary text in more than one split (a model could memorise the test answers)
    - each split keeps at least config.MIN_KEPT of its curated products
    Returns True when every check passed.
    """
    from data_curation import config as curation

    checks = []

    bad = [f"{s}[{i}] ${r['price']}" for s, records in splits.items() for i, r in enumerate(records)
           if not curation.MIN_PRICE <= r["price"] <= curation.MAX_PRICE]
    checks.append((f"price between ${curation.MIN_PRICE:,.2f} and ${curation.MAX_PRICE:,.2f}",
                   f"{len(bad):,} outside, e.g. {'; '.join(bad[:3])}" if bad else None))

    first_split, leaked = {}, []
    for split, records in splits.items():
        for text in {r["text"] for r in records}:
            if text in first_split:
                leaked.append(f"{text.splitlines()[0][:50]!r} in {first_split[text]} and {split}")
            else:
                first_split[text] = split
    checks.append(("no summary in more than one split",
                   f"{len(leaked):,} shared, e.g. {'; '.join(leaked[:3])}" if leaked else None))

    low = [f"{s} kept {len(splits[s]):,} of {n:,} ({len(splits[s]) / n:.1%})"
           for s, n in curated_sizes.items() if n and len(splits[s]) / n < config.MIN_KEPT]
    checks.append((f"every split keeps at least {config.MIN_KEPT:.0%} of its curated products",
                   "; ".join(low) if low else None))

    failed = [c for c in checks if c[1] is not None]
    if not failed:
        print(f"✅ splits passed all {len(checks)} checks")
        return True
    print(f"❌ splits failed {len(failed)} of {len(checks)} checks:")
    for name, reason in checks:
        print(f"  ✅ {name}" if reason is None else f"  ❌ {name}: {reason}")
    return False
