"""Evaluate any price predictor on test items, the same way for every algorithm (linear models, neural nets, LLMs).

    from hub.evaluate import evaluate, compare

    metrics = evaluate(predictor, test)                 # predictor(item) -> price in dollars
    compare({"Linear Regression": m1, "XGBoost": m2})   # one table, one row per algorithm

`evaluate` calls the predictor once per test item, then plots predicted vs true price (each point coloured
by how far off it is) with the price error and R² in the title, and returns the metrics.
"""

import math
from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tqdm.auto import tqdm

Predictor = Callable[[dict], float]                 # one test item (needs "text"; "price" is never passed on) -> price

GOOD = (40.0, 0.20)                                 # green: off by under $40 or under 20% of the true price
OK = (80.0, 0.40)                                   # orange: under $80 or 40%; red: worse
COLORS = {"green": "#2e9e44", "orange": "#f0a020", "red": "#d43c3c"}


def _color(error: float, truth: float) -> str:
    if error < GOOD[0] or error / truth < GOOD[1]:
        return "green"
    if error < OK[0] or error / truth < OK[1]:
        return "orange"
    return "red"


def _name(predictor: Predictor) -> str:
    return getattr(predictor, "name", None) or getattr(predictor, "__name__", None) or type(predictor).__name__


def evaluate(predictor: Predictor, items: list[dict], title: str | None = None, size: int | None = None,
             show: bool = True) -> dict:
    """Run `predictor` on every item, plot the results and return the metrics.

    items: test records with "text" and "price" (e.g. data_preprocess output). The predictor gets the item
           without its price, so it cannot peek at the answer.
    size:  only the first `size` items (quick checks).
    Returns {"name", "items", "error" (mean absolute $), "rmse", "rmsle", "r2", "hits" (share of green points)}.
    """
    items = list(items)[:size] if size else list(items)
    if not items:
        raise ValueError("no test items given")
    name = title or _name(predictor)

    truths, guesses = [], []
    for item in tqdm(items, desc=name, leave=False):
        guess = float(predictor({k: v for k, v in item.items() if k != "price"}))
        if not math.isfinite(guess):
            raise ValueError(f"{name} returned {guess} for {item.get('title') or item['text'][:40]!r}")
        truths.append(float(item["price"]))
        guesses.append(max(guess, 0.0))                 # a negative price is never right: count it as $0

    truths, guesses = np.array(truths), np.array(guesses)
    errors = np.abs(guesses - truths)
    colors = [_color(e, t) for e, t in zip(errors, truths)]
    metrics = {
        "name": name,
        "items": len(items),
        "error": mean_absolute_error(truths, guesses),
        "rmse": math.sqrt(mean_squared_error(truths, guesses)),
        "rmsle": math.sqrt(mean_squared_error(np.log1p(truths), np.log1p(guesses))),
        "r2": r2_score(truths, guesses),
        "hits": colors.count("green") / len(colors),
    }
    if show:
        _plot(truths, guesses, colors, metrics)
    return metrics


def _plot(truths: np.ndarray, guesses: np.ndarray, colors: list[str], m: dict) -> None:
    top = max(truths.max(), guesses.max()) * 1.02
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.plot([0, top], [0, top], color="#7f7f7f", lw=1.5, ls="--", label="perfect prediction")
    for c in COLORS:
        mask = np.array(colors) == c
        ax.scatter(truths[mask], guesses[mask], s=6, alpha=0.6, color=COLORS[c],
                   label=f"{c}: {mask.mean():.0%}")
    ax.set(xlim=(0, top), ylim=(0, top), xlabel="True price (\\$)", ylabel="Predicted price (\\$)")
    ax.set_title(f"{m['name']}  |  error \\${m['error']:,.2f}  RMSE \\${m['rmse']:,.2f}  "   # \\$: not mathtext
                 f"R² {m['r2']:.3f}  hits {m['hits']:.1%}  (n={m['items']:,})")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def compare(results: dict[str, dict] | list[dict]):
    """One row per algorithm, best (lowest error) first (a styled DataFrame; .data is the plain one)."""
    rows = list(results.values()) if isinstance(results, dict) else list(results)
    table = pd.DataFrame(rows).set_index("name").sort_values("error")
    return table.style.format({"error": "${:,.2f}", "rmse": "${:,.2f}", "rmsle": "{:.3f}", "r2": "{:.3f}",
                               "hits": "{:.1%}", "items": "{:,}"})
