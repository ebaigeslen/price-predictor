"""Charts to check the clean products before training. Each function draws one chart and returns the Axes."""

import matplotlib.pyplot as plt
import numpy as np

from data_curation.schema import Product

BLUE = "#257de0"            # the one series color
TEXT = "#191919"            # labels and values
MUTED = "#666666"           # axes, ticks, reference lines
GRID = "#e6e6e6"


def _style(ax, title: str, xlabel: str, ylabel: str):
    """Shared look: light grid behind the data, no top/right frame, muted axes."""
    ax.set_title(title, loc="left", color=TEXT, fontsize=13)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    return ax


def _histogram(values, bins, title: str, xlabel: str, fmt):
    """Histogram with dashed lines (and labels) at the average and the max."""
    values = np.asarray(values)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.hist(values, bins=bins, color=BLUE, edgecolor="white", linewidth=0.5)
    _style(ax, title, xlabel, "products")
    avg, top = values.mean(), values.max()
    for x, name in [(avg, "average"), (top, "max")]:
        ax.axvline(x, color=MUTED, linestyle="--", linewidth=1.2)
        ax.text(x, ax.get_ylim()[1] * 0.97, f" {name} {fmt(x)}", color=TEXT, va="top",
                ha="right" if x == top else "left")
    plt.show()
    return ax


def price_histogram(products: list[Product]):
    """Prices from $0 to $1,000 in $10 bins, with the average and max marked."""
    return _histogram([p.price for p in products], np.arange(0, 1010, 10),
                      "Price ($10 bins)", "price ($)", lambda x: f"${x:,.2f}")


def text_length_histogram(products: list[Product]):
    """Characters of text per product, with the average and max marked."""
    return _histogram([len(p.text) for p in products], 50,
                      "Text length", "characters", lambda x: f"{x:,.0f}")


def category_counts(products: list[Product]):
    """Bar per category, biggest first, with the count written on top of each bar."""
    names, counts = np.unique([p.category for p in products], return_counts=True)
    order = np.argsort(-counts)
    names, counts = names[order], counts[order]
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(names)), 4.5))
    bars = ax.bar(names, counts, color=BLUE, width=0.6)
    ax.bar_label(bars, labels=[f"{c:,}" for c in counts], padding=3, color=TEXT)
    _style(ax, "Products per category", "", "products")
    ax.tick_params(axis="x", rotation=30 if len(names) > 4 else 0)
    ax.margins(y=0.12)
    plt.show()
    return ax


def _scatter(x, y, title: str, xlabel: str, logx: bool = False):
    """Small, see-through dots so dense areas show up darker."""
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.scatter(x, y, s=4, alpha=0.15, color=BLUE, linewidths=0)
    _style(ax, title, xlabel, "price ($)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    if logx:
        ax.set_xscale("log")
    plt.show()
    return ax


def price_vs_weight(products: list[Product]):
    """Price against weight (log scale, as weights span ounces to hundreds of pounds). Products with no weight are left out."""
    known = [p for p in products if p.weight_lbs is not None]
    print(f"{len(known):,} of {len(products):,} products have a weight ({len(known) / len(products):.0%})")
    return _scatter([p.weight_lbs for p in known], [p.price for p in known],
                    "Price vs weight", "weight (lbs, log scale)", logx=True)


def price_vs_text_length(products: list[Product]):
    """Price against characters of text."""
    return _scatter([len(p.text) for p in products], [p.price for p in products],
                    "Price vs text length", "characters")


def _before_after(draw, before: list[Product], after: list[Product], title: str):
    """Two panels side by side (before | after) on the same y scale, drawn by draw(ax, products)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, products, name in [(axes[0], before, "Before"), (axes[1], after, "After")]:
        _style(ax, f"{name} ({len(products):,} products)", "", "% of products" if ax is axes[0] else "")
        draw(ax, products)
    fig.suptitle(title, x=0.01, ha="left", color=TEXT, fontsize=14)
    fig.tight_layout()
    plt.show()
    return axes


def price_before_after(before: list[Product], after: list[Product]):
    """Price histogram before vs after, as % of products in each $25 bin, with the median marked."""
    def draw(ax, products):
        prices = np.array([p.price for p in products])
        ax.hist(prices, bins=np.arange(0, 1025, 25), weights=np.full(len(prices), 100 / len(prices)),
                color=BLUE, edgecolor="white", linewidth=0.5)
        median = np.median(prices)
        ax.axvline(median, color=MUTED, linestyle="--", linewidth=1.2)
        ax.text(median, 0.97, f" median ${median:,.0f}", color=TEXT, va="top", transform=ax.get_xaxis_transform())
        ax.set_xlabel("price ($)", color=MUTED)
    return _before_after(draw, before, after, "Price ($25 bins)")


def categories_before_after(before: list[Product], after: list[Product]):
    """Share of products per category before vs after: horizontal bars, same category order (biggest before first)."""
    from collections import Counter
    count_before, count_after = Counter(p.category for p in before), Counter(p.category for p in after)
    names = sorted(count_before, key=count_before.get)
    fig, axes = plt.subplots(1, 2, figsize=(13, max(4.5, 0.32 * len(names))), sharey=True)
    for ax, products, counts, name in [(axes[0], before, count_before, "Before"), (axes[1], after, count_after, "After")]:
        values = np.array([counts[n] for n in names])
        bars = ax.barh(names, 100 * values / len(products), color=BLUE, height=0.7)
        ax.bar_label(bars, labels=[f"{100 * v / len(products):.1f}% ({v:,})" for v in values], padding=3, color=TEXT, fontsize=8)
        _style(ax, f"{name} ({len(products):,} products)", "% of products", "")
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.margins(x=0.25)
    fig.suptitle("Products per category", x=0.01, ha="left", color=TEXT, fontsize=14)
    fig.tight_layout()
    plt.show()
    return axes


def price_by_split(splits: dict[str, list[Product]]):
    """One price histogram per split, side by side on the same y scale, as % of products in $25 bins, median marked."""
    fig, axes = plt.subplots(1, len(splits), figsize=(5 * len(splits), 4.5), sharey=True)
    for ax, (name, products) in zip(np.atleast_1d(axes), splits.items()):
        prices = np.array([p.price for p in products])
        ax.hist(prices, bins=np.arange(0, 1025, 25), weights=np.full(len(prices), 100 / len(prices)),
                color=BLUE, edgecolor="white", linewidth=0.5)
        median = np.median(prices)
        ax.axvline(median, color=MUTED, linestyle="--", linewidth=1.2)
        ax.text(median, 0.97, f" median ${median:,.0f}", color=TEXT, va="top", transform=ax.get_xaxis_transform())
        _style(ax, f"{name} ({len(products):,} products)", "price ($)", "% of products" if ax is np.atleast_1d(axes)[0] else "")
    fig.suptitle("Price by split ($25 bins)", x=0.01, ha="left", color=TEXT, fontsize=14)
    fig.tight_layout()
    plt.show()
    return axes
