"""Linear Regression on the bag of words: price = bias + one weight per word (on log price).

    python -m training.linear_regression.linear_regression    # (from src/) train, show inputs / outputs, save, evaluate
    run()                                       # the same from a notebook; returns the evaluation metrics
    load()                                      # the saved model: model(item) -> price in dollars
"""

import math

from sklearn.linear_model import LinearRegression

from hub.evaluate import evaluate
from training.data import load_items
from training.linear_regression.bag_of_words import (
    BagOfWordsRegressor, show_bag, show_examples, show_input,
)

NAME = "Linear Regression"
PARAMS: dict = {}


def train(train_items: list[dict], save: bool = True) -> BagOfWordsRegressor:
    """Fit the bag of words + LinearRegression on train_items (and save it to saved/)."""
    model = BagOfWordsRegressor(NAME, LinearRegression(**PARAMS)).fit(train_items)
    if save:
        model.save()
    return model


def show_weights(model: BagOfWordsRegressor, top: int = 10) -> None:
    """The bias and the words that push the price up / down most (weights on log price: +0.1 ~ +10%)."""
    regressor = model.pipeline.named_steps["regressor"]
    order = regressor.coef_.argsort()
    words, weights = model.vocabulary, regressor.coef_
    print(f"bias (log price): {regressor.intercept_:.2f} -> ${math.expm1(regressor.intercept_):,.2f} for an item with none of the words")
    print("words that raise the price most:", ", ".join(f"{words[i]} ({weights[i]:+.2f})" for i in order[::-1][:top]))
    print("words that lower the price most:", ", ".join(f"{words[i]} ({weights[i]:+.2f})" for i in order[:top]), "\n")


def load() -> BagOfWordsRegressor:
    """The saved model (run this script first); model(item) -> price in dollars."""
    return BagOfWordsRegressor.load(NAME)


def run(lite: bool = False) -> dict:
    """Train on the train split, show inputs and outputs, save, then evaluate on the test split."""
    splits = load_items(lite=lite)
    train_items, test = splits["train"], splits["test"]
    print(f"{NAME} | train {len(train_items):,} | test {len(test):,}\n")

    show_input(train_items)
    model = train(train_items)
    show_bag(model, train_items)
    show_weights(model)
    show_examples(model, test)
    return evaluate(model, test)


if __name__ == "__main__":
    print(run())
