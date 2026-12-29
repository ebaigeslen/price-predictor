"""Random Forest on the bag of words: the average of many decision trees, each trained on a random sample.

    python -m training.linear_regression.random_forest    # (from src/) train, show inputs / outputs, save, evaluate
    run()                                       # the same from a notebook; returns the evaluation metrics
    load()                                      # the saved model: model(item) -> price in dollars
"""

from sklearn.ensemble import RandomForestRegressor

from hub.evaluate import evaluate
from training.data import load_items
from training.linear_regression import config
from training.linear_regression.bag_of_words import (
    BagOfWordsRegressor, show_bag, show_examples, show_input, show_importance,
)

NAME = "Random Forest"
PARAMS = {"n_estimators": 100, "min_samples_leaf": 3, "max_features": "sqrt", "n_jobs": -1, "random_state": config.SEED}


def train(train_items: list[dict], save: bool = True) -> BagOfWordsRegressor:
    """Fit the bag of words + RandomForestRegressor on train_items (and save it to saved/)."""
    model = BagOfWordsRegressor(NAME, RandomForestRegressor(**PARAMS)).fit(train_items)
    if save:
        model.save()
    return model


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
    forest = model.pipeline.named_steps["regressor"].estimators_
    print(f"{len(forest)} trees | average depth {sum(t.get_depth() for t in forest) / len(forest):.0f} "
          f"| average leaves {sum(t.get_n_leaves() for t in forest) / len(forest):,.0f}")
    show_importance(model)
    show_examples(model, test)
    return evaluate(model, test)


if __name__ == "__main__":
    print(run())
