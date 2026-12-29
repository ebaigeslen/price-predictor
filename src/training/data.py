"""The pre-processed items every model trains and is tested on (data_preprocess/output/).

    splits = load_items()              # {"train": [...], "validation": [...], "test": [...]}
    splits = load_items(lite=True)     # the lite splits (4,000 / 400 / 400), for quick experiments

An item is a dict: title, category, brand, description, details, text (the 5 fields in a fixed format), price.
"""

from data_preprocess import config as preprocess
from data_preprocess.pipeline import load_splits

SPLITS = ("train", "validation", "test")


def load_items(lite: bool = False) -> dict[str, list[dict]]:
    """{split: items} from data_preprocess/output/ (run data_preprocess.pipeline.run_pipeline first)."""
    splits = load_splits(preprocess.FINAL_DIR)
    prefix = "lite_" if lite else ""
    return {split: splits[prefix + split] for split in SPLITS}


def load_test(lite: bool = False) -> list[dict]:
    """Only the test items: what every algorithm is scored on."""
    return load_items(lite)["test"]
