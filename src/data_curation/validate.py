"""Check the train / validation / test splits before training; report every problem, not just the first."""

import math

from . import config
from .schema import Product

MAX_EXAMPLES = 3                    # how many bad products to name in a failure reason
MAX_PRICE_GAP = 0.10                # validation / test average price must be within 10% of train's


def _examples(bad: list[str]) -> str:
    more = f" (+{len(bad) - MAX_EXAMPLES:,} more)" if len(bad) > MAX_EXAMPLES else ""
    return "; ".join(bad[:MAX_EXAMPLES]) + more


def _short(title: str) -> str:
    return repr(title[:40] + ("..." if len(title) > 40 else ""))


def _check_missing(splits: dict[str, list[Product]]) -> str | None:
    bad = []
    for name, products in splits.items():
        for i, p in enumerate(products):
            missing = [f for f, v in [("title", p.title), ("text", p.text)] if not v or not str(v).strip()]
            if p.price is None or (isinstance(p.price, float) and math.isnan(p.price)):
                missing.append("price")
            if missing:
                bad.append(f"{name}[{i}] missing {', '.join(missing)}")
    return f"{len(bad):,} products: {_examples(bad)}" if bad else None


def _check_price(splits: dict[str, list[Product]]) -> str | None:
    bad = [f"{name} {_short(p.title)} ${p.price:,.2f}"
           for name, products in splits.items() for p in products
           if p.price is not None and not config.MIN_PRICE <= p.price <= config.MAX_PRICE]
    return f"{len(bad):,} outside ${config.MIN_PRICE:,.2f}-${config.MAX_PRICE:,.2f}: {_examples(bad)}" if bad else None


def _check_length(splits: dict[str, list[Product]]) -> str | None:
    bad = [f"{name} {_short(p.title)} {len(p.text or ''):,} chars"
           for name, products in splits.items() for p in products
           if not config.MIN_CHARS <= len(p.text or "") <= config.MAX_CHARS_TOTAL]
    return f"{len(bad):,} outside {config.MIN_CHARS:,}-{config.MAX_CHARS_TOTAL:,} chars: {_examples(bad)}" if bad else None


def _check_category(splits: dict[str, list[Product]], categories: list[str]) -> str | None:
    allowed = set(categories)
    unknown = sorted({p.category for products in splits.values() for p in products} - allowed)
    if not unknown:
        return None
    count = sum(p.category in unknown for products in splits.values() for p in products)
    return f"{count:,} products in categories not in CATEGORIES: {_examples(unknown)}"


def _check_leakage(splits: dict[str, list[Product]]) -> str | None:
    seen: dict[str, str] = {}                               # title -> first split it was seen in
    bad = []
    for name, products in splits.items():
        for title in {p.title for p in products}:
            if title in seen:
                bad.append(f"{_short(title)} in {seen[title]} and {name}")
            else:
                seen[title] = name
    return f"{len(bad):,} titles in more than one split: {_examples(bad)}" if bad else None


def _check_sizes(splits: dict[str, list[Product]], expected: dict[str, int | None]) -> str | None:
    bad = [f"{name} has {len(splits[name]):,}, expected {size:,}"
           for name, size in expected.items() if size is not None and len(splits[name]) != size]
    return "; ".join(bad) if bad else None


def _check_avg_price(splits: dict[str, list[Product]]) -> str | None:
    def avg(products):
        prices = [p.price for p in products if p.price is not None]
        return sum(prices) / len(prices) if prices else float("nan")

    train_avg = avg(splits["train"])
    bad = []
    for name in ("validation", "test"):
        a = avg(splits[name])
        gap = abs(a - train_avg) / train_avg if train_avg else float("inf")
        if not gap <= MAX_PRICE_GAP:
            bad.append(f"{name} ${a:,.2f} is {gap:.1%} from train ${train_avg:,.2f}")
    return "; ".join(bad) if bad else None


def validate(
    train: list[Product], validation: list[Product], test: list[Product],
    lite: bool = False, categories: list[str] | None = None,
) -> bool:
    """Run every check on the three splits; print one line if all pass, else the full ✅ / ❌ report.

    lite=True compares the sizes with LITE_*_SIZE instead of the full split sizes
    (full train has no fixed size: it is whatever is left after validation and test).
    categories: the categories this run loaded; default config.CATEGORIES.
    Returns True when every check passed.
    """
    splits = {"train": train, "validation": validation, "test": test}
    if lite:
        expected = {"train": config.LITE_TRAIN_SIZE, "validation": config.LITE_VALIDATION_SIZE, "test": config.LITE_TEST_SIZE}
    else:
        expected = {"train": config.SAMPLE_SIZE - config.VALIDATION_SIZE - config.TEST_SIZE,
                    "validation": config.VALIDATION_SIZE, "test": config.TEST_SIZE}

    checks = [
        ("no missing title, text or price", _check_missing(splits)),
        (f"price between ${config.MIN_PRICE:,.2f} and ${config.MAX_PRICE:,.2f}", _check_price(splits)),
        (f"text length between {config.MIN_CHARS:,} and {config.MAX_CHARS_TOTAL:,}", _check_length(splits)),
        ("every category in CATEGORIES", _check_category(splits, categories or config.CATEGORIES)),
        ("no title in more than one split", _check_leakage(splits)),
        ("split sizes match config", _check_sizes(splits, expected)),
        (f"validation / test average price within {MAX_PRICE_GAP:.0%} of train", _check_avg_price(splits)),
    ]

    label = "lite" if lite else "full"
    sizes = " / ".join(f"{len(s):,}" for s in splits.values())
    failed = [c for c in checks if c[1] is not None]
    if not failed:
        print(f"✅ {label} splits ({sizes}) passed all {len(checks)} checks")
        return True

    print(f"❌ {label} splits ({sizes}) failed {len(failed)} of {len(checks)} checks:")
    for name, reason in checks:
        print(f"  ✅ {name}" if reason is None else f"  ❌ {name}: {reason}")
    return False
