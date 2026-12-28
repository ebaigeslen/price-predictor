"""Remove duplicate products: same title, or same text."""

import random
from collections import Counter

from . import config
from .schema import Product


def dedupe(products: list[Product]) -> list[Product]:
    """Shuffle a copy (with SEED), drop repeated titles, then repeated texts; print what was dropped.

    Shuffling first means the copy that is kept is random, but the same every run.
    The input list is not changed.
    """
    shuffled = products.copy()
    random.Random(config.SEED).shuffle(shuffled)

    seen_titles, by_title, title_dropped = set(), [], Counter()
    for p in shuffled:
        if p.title in seen_titles:
            title_dropped[p.category] += 1
        else:
            seen_titles.add(p.title)
            by_title.append(p)

    seen_texts, by_text, text_dropped = set(), [], Counter()
    for p in by_title:
        if p.text in seen_texts:
            text_dropped[p.category] += 1
        else:
            seen_texts.add(p.text)
            by_text.append(p)

    print(f"{len(products):,} → {len(by_title):,} after titles → {len(by_text):,} after text")
    before = Counter(p.category for p in products)
    print(f"\n{'category':30} {'before':>7} {'title':>7} {'text':>7} {'after':>7}")
    for category in sorted(before):
        t, x = title_dropped[category], text_dropped[category]
        print(f"{category:30} {before[category]:>7,} {-t:>7,} {-x:>7,} {before[category] - t - x:>7,}")
    return by_text
