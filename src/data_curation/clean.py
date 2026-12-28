"""Turn raw products (from ingest.load_raw) into clean Product rows, or reject them."""

import json
import re
from collections import Counter

from pydantic import ValidationError

from . import config
from .schema import Product

# Product codes such as "B07XJ8C8F5": 7+ characters of A-Z/0-9 with at least one letter AND one digit.
# The lookaheads stay inside the word, so plain capital words like "WATERPROOF" are kept.
PRODUCT_CODE = re.compile(r"\b(?=[A-Z0-9]*[A-Z])(?=[A-Z0-9]*\d)[A-Z0-9]{7,}\b")

# How many pounds one unit is worth.
POUNDS_PER_UNIT = {
    "pounds": 1.0,
    "pound": 1.0,
    "lbs": 1.0,
    "ounces": 1 / 16,
    "ounce": 1 / 16,
    "grams": 1 / 453.592,
    "milligrams": 1 / 453_592,
    "kilograms": 2.20462,
}

# Where a weight can be written in details: "Item Weight" first, then the dimensions keys
# (e.g. "18 x 16 x 13.5 inches; 26.5 Pounds" -> the part after ";").
WEIGHT_KEYS = ["Item Weight", "Product Dimensions", "Package Dimensions"]


def clean_text(value: str | list) -> str:
    """Join a list into one string, squash spaces/newlines, cut to MAX_CHARS_PER_FIELD."""
    if isinstance(value, list):
        value = " ".join(str(v) for v in value)
    value = re.sub(r"\s+", " ", str(value)).strip()
    return value[: config.MAX_CHARS_PER_FIELD]


def remove_product_codes(text: str) -> str:
    """Delete product codes, which say nothing about price."""
    return re.sub(r" {2,}", " ", PRODUCT_CODE.sub("", text))


def parse_weight(details: dict) -> float | None:
    """Read the weight from details and convert it to pounds; None if missing or unreadable."""
    for key in WEIGHT_KEYS:
        value = details.get(key)
        if not value:
            continue
        if key != "Item Weight":
            if ";" not in value:
                continue
            value = value.split(";")[-1]              # "... inches; 26.5 Pounds" -> "26.5 Pounds"
        parts = value.strip().lower().split()
        if len(parts) < 2:
            continue
        try:
            amount = float(parts[0].replace(",", ""))
        except ValueError:
            continue
        unit = parts[1]
        if unit == "hundredths" and len(parts) > 2 and parts[2] == "pounds":
            pounds = amount / 100
        elif unit in POUNDS_PER_UNIT:
            pounds = amount * POUNDS_PER_UNIT[unit]
        else:
            continue
        return pounds if pounds > 0 else None
    return None


def build_text(product: dict) -> str:
    """Title + description + features + details (junk keys removed), cleaned and cut to MAX_CHARS_TOTAL."""
    details = {k: v for k, v in product["details"].items() if k not in config.REMOVE_DETAIL_KEYS}
    parts = [
        product["title"],
        clean_text(product["description"]),
        clean_text(product["features"]),
        json.dumps(details, ensure_ascii=False) if details else "",
    ]
    text = "\n".join(p for p in parts if p)
    return remove_product_codes(text).strip()[: config.MAX_CHARS_TOTAL]


def clean_product(product: dict) -> tuple[Product | None, str]:
    """Clean one raw product. Returns (Product, "kept") or (None, reason it was rejected)."""
    price = product["price"]
    if price is None:
        return None, "no price"
    if not config.MIN_PRICE <= price <= config.MAX_PRICE:
        return None, "price out of range"

    text = build_text(product)
    if len(text) < config.MIN_CHARS:
        return None, "text too short"

    try:
        clean = Product(
            title=product["title"],
            category=product["category"],
            price=price,
            text=text,
            weight_lbs=parse_weight(product["details"]),
        )
    except ValidationError:
        return None, "failed schema"
    return clean, "kept"


def clean_category(products: list[dict]) -> list[Product]:
    """Clean a list of raw products, print why rows were dropped, return the kept Products."""
    kept, reasons = [], Counter()
    for product in products:
        clean, reason = clean_product(product)
        reasons[reason] += 1
        if clean is not None:
            kept.append(clean)
    total = len(products)
    print(f"kept {len(kept):,} of {total:,} ({len(kept) / max(total, 1):.0%})")
    for reason, count in reasons.most_common():
        if reason != "kept":
            print(f"  dropped {count:>7,}  {reason}")
    return kept
