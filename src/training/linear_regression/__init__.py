"""Bag of words + three regressors, one script each:

    linear_regression.py   Linear Regression
    random_forest.py       Random Forest
    xgboost_model.py       XGBoost

Each script trains its model, shows the inputs and outputs, saves it to saved/ and ends with the evaluation
(hub.evaluate.evaluate on the test split). Shared by all three: bag_of_words.py and config.py; the items come
from training.data.

    python -m training.linear_regression.random_forest      # (from src/) one algorithm, start to finish
    from training.linear_regression import predictors
    predictors()                                            # {name: saved model}: model(item) -> price
"""

from importlib import import_module

SCRIPTS = {"Linear Regression": "linear_regression", "Random Forest": "random_forest", "XGBoost": "xgboost_model"}


def predictors(names: list[str] | None = None) -> dict:
    """{name: trained model} loaded from saved/ (run each algorithm's script first).

    The scripts are imported here, not at package import, so `python -m` runs each of them only once.
    """
    return {name: import_module(f"{__name__}.{SCRIPTS[name]}").load() for name in (names or SCRIPTS)}
