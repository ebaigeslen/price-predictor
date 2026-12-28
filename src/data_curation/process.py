"""Clean the output of ingest.load_raw in parallel: one category per worker process."""

import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
from tqdm.auto import tqdm

from . import config
from .clean import clean_product
from .schema import Product


def _process_category(category: str, raw: list[dict]) -> tuple[str, list[Product], int, Counter]:
    """Worker: clean one category's raw products. Returns (category, kept, raw count, reasons)."""
    kept, reasons = [], Counter()
    for product in raw:
        clean, reason = clean_product(product)
        reasons[reason] += 1
        if clean is not None:
            kept.append(clean)
    return category, kept, len(raw), reasons


def _main_reasons(reasons: Counter, top: int = 3) -> str:
    """'no price 4,210 · text too short 1,032' — the biggest drop reasons, largest first."""
    dropped = [(r, n) for r, n in reasons.most_common() if r != "kept"]
    return " · ".join(f"{r} {n:,}" for r, n in dropped[:top])


def process_categories(
    data: dict[str, list[dict]], max_workers: int | None = None
) -> tuple[list[Product], pd.DataFrame]:
    """Clean every category of `data` (the output of load_raw) in parallel, one per worker, with a progress bar.

    Returns (all kept Products in one list, one summary row per category:
    raw, kept, keep %, main reasons dropped). The list is ordered by category
    name so results are the same every run.
    """
    max_workers = max_workers or max(1, min(len(data), (os.cpu_count() or 2) - 1))
    results = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_process_category, c, raw) for c, raw in data.items()]
        for future in tqdm(as_completed(futures), total=len(futures), desc="categories"):
            category, kept, raw_count, reasons = future.result()
            results[category] = (kept, raw_count, reasons)

    products, rows = [], []
    for category in sorted(results):
        kept, raw_count, reasons = results[category]
        products.extend(kept)
        rows.append({
            "category": category,
            "raw": raw_count,
            "kept": len(kept),
            "keep %": round(100 * len(kept) / raw_count, 1) if raw_count else 0.0,
            "main reasons dropped": _main_reasons(reasons),
        })
    table = pd.DataFrame(rows).set_index("category")
    return products, table


def all_categories() -> list[str]:
    """Every category that has a raw file, e.g. 'All Beauty' for meta_All_Beauty.jsonl."""
    return sorted(p.stem.removeprefix("meta_").replace("_", " ") for p in config.RAW_DIR.glob("meta_*.jsonl"))
