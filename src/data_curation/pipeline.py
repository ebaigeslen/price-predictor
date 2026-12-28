"""Run the whole data curation pipeline: categories in, saved train / validation / test out.

check categories -> load -> clean -> dedupe -> balance -> split -> lite -> validate -> save

Each step prints ✅ with a short summary. If a step fails, it prints ❌ with the step
and the reason, and the pipeline stops (later steps would only work on bad data).
Publishing is NOT part of this: run it separately on the files in OUTPUT_DIR.
"""

import contextlib
import difflib
import io
from dataclasses import dataclass
from pathlib import Path

from . import config
from .balance import balance
from .dedupe import dedupe
from .ingest import load_raw
from .process import all_categories, process_categories
from .schema import Product
from .split import make_lite, split
from .validate import validate

SPLIT_NAMES = ["train", "validation", "test", "lite_train", "lite_validation", "lite_test"]


class PipelineError(Exception):
    """A pipeline step failed; the message names the step and the reason."""


@dataclass
class CurationResult:
    train: list[Product]
    validation: list[Product]
    test: list[Product]
    lite_train: list[Product]
    lite_validation: list[Product]
    lite_test: list[Product]
    output_dir: Path

    def sizes(self) -> dict[str, int]:
        return {name: len(getattr(self, name)) for name in SPLIT_NAMES}


def check_categories(categories: list[str]) -> list[str]:
    """Return the categories without repeats; raise if the list is empty or a name has no raw file."""
    if not categories:
        raise ValueError("no categories given")
    available = all_categories()
    if not available:
        raise FileNotFoundError(f"no meta_*.jsonl files in {config.RAW_DIR}")
    unknown = [c for c in categories if c not in available]
    if unknown:
        hints = []
        for c in unknown:
            close = difflib.get_close_matches(c, available, n=1)
            hints.append(f"{c!r}" + (f" (did you mean {close[0]!r}?)" if close else ""))
        raise ValueError(f"no raw file for {', '.join(hints)}. Available: {', '.join(available)}")
    return list(dict.fromkeys(categories))


def save_splits(result: CurationResult) -> None:
    """Write each split as JSON Lines (one Product per line), replacing the files of an older run."""
    out = result.output_dir
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.jsonl"):
        old.unlink()
    for name in SPLIT_NAMES:
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for p in getattr(result, name):
                fh.write(p.model_dump_json() + "\n")


def load_splits(output_dir: Path = config.OUTPUT_DIR) -> dict[str, list[Product]]:
    """Read back the splits saved by run_pipeline, e.g. for publishing."""
    missing = [n for n in SPLIT_NAMES if not (output_dir / f"{n}.jsonl").exists()]
    if missing:
        raise FileNotFoundError(f"missing {', '.join(missing)} in {output_dir}: run run_pipeline first")
    splits = {}
    for name in SPLIT_NAMES:
        with (output_dir / f"{name}.jsonl").open(encoding="utf-8") as fh:
            splits[name] = [Product.model_validate_json(line) for line in fh if line.strip()]
    return splits


def run_pipeline(
    categories: list[str] | None = None, output_dir: Path = config.OUTPUT_DIR, verbose: bool = False
) -> CurationResult:
    """Run every curation step on `categories` (default config.CATEGORIES) and save the splits to output_dir.

    verbose=True also shows the detailed output of each step (dedupe table, validation report on success).
    Raises PipelineError, after printing which step failed and why.
    """
    categories = list(config.CATEGORIES if categories is None else categories)
    steps = 9
    state: dict = {}

    def step(n: int, name: str, fn, summary):
        print(f"[{n}/{steps}] {name} ...", end=" ", flush=True)
        buffer = io.StringIO()
        try:
            with contextlib.redirect_stdout(buffer):
                value = fn()
        except Exception as exc:
            print(f"\n❌ step {n}/{steps} '{name}' failed: {type(exc).__name__}: {exc}")
            if buffer.getvalue().strip():
                print(buffer.getvalue().rstrip())
            raise PipelineError(f"step {n}/{steps} '{name}' failed (reason printed above)") from None
        print(f"✅ {summary(value)}")
        if verbose and buffer.getvalue().strip():
            print(buffer.getvalue().rstrip())
        return value

    cats = step(1, "check categories", lambda: check_categories(categories),
                lambda v: f"{len(v)} categories found in {config.RAW_DIR.name}/")

    def load():
        data = load_raw(cats)
        empty = [c for c, raw in data.items() if not raw]
        if len(empty) == len(data):
            raise ValueError("every raw file is empty")
        return data
    data = step(2, "load", load, lambda d: f"{sum(map(len, d.values())):,} raw products")

    def clean():
        products, table = process_categories(data)
        if not products:
            raise ValueError(f"no product survived cleaning:\n{table.to_string()}")
        state["no_kept"] = [c for c in cats if c not in {p.category for p in products}]
        return products
    products = step(3, "clean", clean, lambda v: f"{len(v):,} products kept")
    if state["no_kept"]:
        print(f"   ⚠️  no usable products (no price / too little text) in: {', '.join(state['no_kept'])}")

    unique = step(4, "dedupe", lambda: dedupe(products), lambda v: f"{len(v):,} unique products")
    balanced = step(5, "balance", lambda: balance(unique),
                    lambda v: f"{len(v):,} products from {len({p.category for p in v})} categories")
    train, validation, test = step(6, "split", lambda: split(balanced),
                                   lambda v: " / ".join(f"{len(s):,}" for s in v) + " (train / validation / test)")
    lite = step(7, "lite", lambda: make_lite(train, validation, test),
                lambda v: " / ".join(f"{len(s):,}" for s in v) + " (lite train / validation / test)")

    def check():
        full_ok = validate(train, validation, test, categories=cats)
        lite_ok = validate(*lite, lite=True, categories=cats)
        if not (full_ok and lite_ok):
            raise ValueError("validation report:")
    step(8, "validate", check, lambda _: "full and lite splits passed every check")

    result = CurationResult(train, validation, test, *lite, output_dir=Path(output_dir))
    step(9, "save", lambda: save_splits(result), lambda _: f"6 files written to {result.output_dir}")
    return result
