"""Pick a balanced random subset: every category gets a fair share, and inside each one
prices and text lengths are evened out so no range dominates."""

from collections import Counter, defaultdict

import numpy as np

from . import config
from .schema import Product


def category_quotas(counts: dict[str, int], total: int) -> dict[str, int]:
    """Split `total` as evenly as possible over the categories ("water-filling").

    A category with fewer products than its equal share gives all of them; what it
    could not fill is shared out again over the bigger categories.
    """
    quotas, left, open_cats = {}, total, sorted(counts, key=counts.get)
    while open_cats:
        share = left // len(open_cats)
        small = [c for c in open_cats if counts[c] <= share]
        if not small:
            for i, c in enumerate(open_cats):                  # spread the remainder 1 by 1
                quotas[c] = share + (i < left - share * len(open_cats))
            break
        for c in small:
            quotas[c] = counts[c]
            left -= counts[c]
        open_cats = [c for c in open_cats if c not in small]
    return quotas


def _bin(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.digitize(values, edges[1:-1])


def _flatten_weights(products: list[Product]) -> np.ndarray:
    """Weight = 1 / (products in the same price bin) ** PRICE_FLATTEN
              * 1 / (products in the same length bin) ** LENGTH_FLATTEN.

    Bins are counted inside one category, so crowded ranges (e.g. $10-$20) get
    picked less often and rare ones (e.g. $500+) more often.
    """
    prices = np.array([p.price for p in products])
    lengths = np.array([len(p.text) for p in products])
    price_bin = _bin(np.log(prices), np.linspace(np.log(config.MIN_PRICE), np.log(config.MAX_PRICE), config.PRICE_BINS + 1))
    length_bin = _bin(lengths, np.linspace(config.MIN_CHARS, config.MAX_CHARS_TOTAL, config.LENGTH_BINS + 1))
    price_count = Counter(price_bin.tolist())
    length_count = Counter(length_bin.tolist())
    return np.array([
        price_count[pb] ** -config.PRICE_FLATTEN * length_count[lb] ** -config.LENGTH_FLATTEN
        for pb, lb in zip(price_bin.tolist(), length_bin.tolist())
    ])


def balance(products: list[Product]) -> list[Product]:
    """Pick SAMPLE_SIZE products without repeats, then shuffle (all with SEED).

    1. each category gets a quota from category_quotas (equal shares);
    2. inside a category, products are drawn with _flatten_weights, so price and
       text length are spread out instead of piling up at cheap / short items.
    The input list is not changed.
    """
    if len(products) <= config.SAMPLE_SIZE:
        raise ValueError(
            f"SAMPLE_SIZE {config.SAMPLE_SIZE:,} must be smaller than the {len(products):,} products: "
            f"add categories, or lower SAMPLE_SIZE in config.py (about {len(products) * 0.3:,.0f}, 30%, "
            f"leaves room to balance prices; then lower VALIDATION_SIZE, TEST_SIZE and the LITE sizes to match)"
        )

    by_category = defaultdict(list)
    for p in products:
        by_category[p.category].append(p)
    quotas = category_quotas({c: len(ps) for c, ps in by_category.items()}, config.SAMPLE_SIZE)

    rng = np.random.default_rng(config.SEED)
    picked = []
    for category in sorted(by_category):
        group, quota = by_category[category], quotas[category]
        if quota >= len(group):
            picked.extend(group)
            continue
        weights = _flatten_weights(group)
        idx = rng.choice(len(group), size=quota, replace=False, p=weights / weights.sum())
        picked.extend(group[i] for i in idx)

    order = rng.permutation(len(picked))
    return [picked[i] for i in order]
