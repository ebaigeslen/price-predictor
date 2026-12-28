"""Load the raw meta_*.jsonl files into a python dict."""

import json

from . import config


def load_raw(categories: list[str] | None = None) -> dict[str, list[dict]]:
    """Return {category: [product, ...]} for every raw file (or only `categories`).

    The raw files are JSON Lines, one product per line. Some fields mix types
    (price can be the string "—", details values can be str, list or dict), so
    every product is parsed into the same keys with the same types.
    """
    data = {}
    for path in sorted(config.RAW_DIR.glob("meta_*.jsonl")):
        category = path.stem.removeprefix("meta_").replace("_", " ")   # meta_All_Beauty -> All Beauty
        if categories and category not in categories:
            continue

        products = []
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                raw = json.loads(line)

                price = raw.get("price")
                details = {}
                for key, value in (raw.get("details") or {}).items():
                    if isinstance(value, dict):                          # e.g. Best Sellers Rank
                        value = "; ".join(f"{k}: {v}" for k, v in value.items())
                    elif isinstance(value, list):
                        value = ", ".join(str(v) for v in value)
                    details[key] = str(value).strip()
                author = raw.get("author")

                products.append({
                    "parent_asin": raw["parent_asin"],
                    "category": category,                                # from the file name; main_category is unreliable
                    "main_category": raw.get("main_category") or None,
                    "title": (raw.get("title") or "").strip(),
                    "subtitle": raw.get("subtitle"),
                    "author": author.get("name") if isinstance(author, dict) else author,
                    "price": float(price) if isinstance(price, (int, float)) else None,
                    "store": raw.get("store"),
                    "average_rating": raw.get("average_rating"),
                    "rating_number": raw.get("rating_number"),
                    "features": [s.strip() for s in raw.get("features") or [] if s and s.strip()],
                    "description": [s.strip() for s in raw.get("description") or [] if s and s.strip()],
                    "categories": raw.get("categories") or [],
                    "details": details,
                    "images": [i.get("hi_res") or i.get("large") for i in raw.get("images") or []],
                })

        data[category] = products
    return data


def show_categories() -> dict[str, list[dict]]:
    """Load only the categories in config.CATEGORIES, print each with its product count, and return them."""
    data = load_raw(config.CATEGORIES)
    for category in config.CATEGORIES:
        if category in data:
            products = data[category]
            priced = sum(p["price"] is not None for p in products)
            print(f"{category:30} {len(products):>7,} products  {priced:>7,} with a price")
        else:
            print(f"{category:30} no raw file in {config.RAW_DIR}")
    return data
