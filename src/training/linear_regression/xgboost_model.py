"""XGBoost on the bag of words: trees added one after another, each fixing the errors of the ones before.

    python -m training.linear_regression.xgboost_model    # (from src/) train, show inputs / outputs, save, evaluate
    run()                                       # the same from a notebook; returns the evaluation metrics
    load()                                      # the saved model: model(item) -> price in dollars
"""

from xgboost import XGBRegressor

from hub.evaluate import evaluate
from training.data import load_items
from training.linear_regression import config
from training.linear_regression.bag_of_words import (
    BagOfWordsRegressor, show_bag, show_examples, show_input, show_importance,
)

NAME = "XGBoost"
PARAMS = {"n_estimators": 800, "learning_rate": 0.05, "max_depth": 8, "subsample": 0.8,
          "colsample_bytree": 0.5, "tree_method": "hist", "n_jobs": -1, "random_state": config.SEED}


def train(train_items: list[dict], save: bool = True) -> BagOfWordsRegressor:
    """Fit the bag of words + XGBRegressor on train_items (and save it to saved/)."""
    model = BagOfWordsRegressor(NAME, XGBRegressor(**PARAMS)).fit(train_items)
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
    print(f"{PARAMS['n_estimators']} boosting rounds | max depth {PARAMS['max_depth']} | learning rate {PARAMS['learning_rate']}")
    show_importance(model)
    show_examples(model, test)
    return evaluate(model, test)


if __name__ == "__main__":
    print(run())
