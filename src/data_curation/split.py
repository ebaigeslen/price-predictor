"""Split the balanced products into train / validation / test, plus a small lite version.

Every split (and every lite prefix) gets the same mix of categories, prices and text lengths.
"""

import numpy as np

from . import config
from .schema import Product

Splits = tuple[list[Product], list[Product], list[Product]]

GOLDEN = (np.sqrt(5) - 1) / 2       # 0.618...; steps of it never line up, so any run of them is spread out


def stratified_order(products: list[Product]) -> list[Product]:
    """Reorder so that ANY run of consecutive products is a small copy of the whole list.

    1. sort by (category, price bin, text length), so similar products sit next to each other;
    2. walk that sorted list in golden-ratio steps (0, 0.618, 0.236, 0.854, ... of the way along).
    Each run of the result then holds products from every part of the sorted list:
    every category, every price range, every length.
    """
    edges = np.linspace(np.log(config.MIN_PRICE), np.log(config.MAX_PRICE), config.PRICE_BINS + 1)
    price_bin = np.digitize(np.log([p.price for p in products]), edges[1:-1])
    ranked = sorted(range(len(products)), key=lambda i: (products[i].category, price_bin[i], len(products[i].text)))
    walk = np.argsort((np.arange(len(products)) * GOLDEN) % 1.0, kind="stable")
    return [products[ranked[i]] for i in walk]


def split(products: list[Product]) -> Splits:
    """Cut the products into (train, validation, test); no product is in two splits.

    The list is put in stratified_order first, then validation = first VALIDATION_SIZE,
    test = next TEST_SIZE, train = everything after. Because every run of that order is
    a small copy of the whole, all three splits share the same categories, prices and lengths.
    The input list is not changed.
    """
    held_out = config.VALIDATION_SIZE + config.TEST_SIZE
    if held_out >= len(products):
        raise ValueError(f"VALIDATION_SIZE + TEST_SIZE ({held_out:,}) must be smaller than the {len(products):,} products")

    ordered = stratified_order(products)
    validation = ordered[: config.VALIDATION_SIZE]
    test = ordered[config.VALIDATION_SIZE : held_out]
    train = ordered[held_out:]
    return train, validation, test


def make_lite(train: list[Product], validation: list[Product], test: list[Product]) -> Splits:
    """Take the first LITE_*_SIZE products of each split.

    Each split is still in stratified_order, so its first part has the same mix as the
    whole split; no overlap, because each lite part comes from its own split.
    """
    for name, part, size in [
        ("train", train, config.LITE_TRAIN_SIZE),
        ("validation", validation, config.LITE_VALIDATION_SIZE),
        ("test", test, config.LITE_TEST_SIZE),
    ]:
        if size > len(part):
            raise ValueError(f"LITE {name} size {size:,} is bigger than the {len(part):,} {name} products")

    return (
        train[: config.LITE_TRAIN_SIZE],
        validation[: config.LITE_VALIDATION_SIZE],
        test[: config.LITE_TEST_SIZE],
    )
