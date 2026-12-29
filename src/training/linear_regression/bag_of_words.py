"""Bag of words + any scikit-learn regressor = a price predictor.

    vectorizer = make_vectorizer()              # text -> counts of the MAX_FEATURES most common words / pairs
    model = BagOfWordsRegressor("Random Forest", RandomForestRegressor(...)).fit(train)
    model(item)                                 # -> price in dollars (what hub.evaluate calls)
    model.save(); BagOfWordsRegressor.load("Random Forest")                 # saved/<name>.joblib
    show_input(train); show_bag(model, train); show_examples(model, test)   # what goes in and comes out

Shared by every algorithm script of this family (linear_regression.py, random_forest.py, xgboost_model.py).
"""

import re
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import Pipeline

from . import config


FIELD_LABEL = re.compile(r"^\s*(?:title|category|brand|description|details)\s*:\s*", re.IGNORECASE)
_FIELD_ANALYZER = CountVectorizer(ngram_range=config.NGRAM_RANGE, stop_words=config.STOP_WORDS).build_analyzer()


def analyze(text: str) -> list[str]:
    """Words and word pairs of each field separately, without the 'Title:' / 'Brand:' ... labels: every
    item has them, so they say nothing about the price, and no word pair spans two fields."""
    return [token for line in text.splitlines() for token in _FIELD_ANALYZER(FIELD_LABEL.sub("", line))]


def make_vectorizer() -> CountVectorizer:
    """Text -> one column per word / word pair kept (the MAX_FEATURES most common, in at least MIN_DF items)."""
    return CountVectorizer(analyzer=analyze, max_features=config.MAX_FEATURES, min_df=config.MIN_DF,
                           binary=config.BINARY)


def texts(items: list[dict]) -> list[str]:
    return [item[config.TEXT_FIELD] for item in items]


def prices(items: list[dict]) -> np.ndarray:
    return np.array([item["price"] for item in items], dtype=float)


def _file_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") + ".joblib"


class BagOfWordsRegressor:
    """A scikit-learn Pipeline (CountVectorizer -> regressor) that takes items and returns dollars."""

    def __init__(self, name: str, regressor, log_target: bool = config.LOG_TARGET):
        self.name = name
        self.log_target = log_target
        self.pipeline = Pipeline([("bag_of_words", make_vectorizer()), ("regressor", regressor)])
        self.train_seconds: float | None = None

    # --- training ----------------------------------------------------------------
    def fit(self, train: list[dict]) -> "BagOfWordsRegressor":
        y = prices(train)
        start = time.perf_counter()
        self.pipeline.fit(texts(train), np.log1p(y) if self.log_target else y)
        self.train_seconds = time.perf_counter() - start
        regressor = self.pipeline.named_steps["regressor"]
        if "n_jobs" in regressor.get_params():          # all cores to train; one to predict, since evaluate asks
            regressor.set_params(n_jobs=1)              # one item at a time (threads would cost more than they save)
        print(f"✅ {self.name} trained on {len(train):,} items in {self.train_seconds:,.1f}s "
              f"({len(self.vocabulary):,} words in the bag)")
        return self

    # --- prediction --------------------------------------------------------------
    def predict_many(self, items: list[dict]) -> np.ndarray:
        raw = self.pipeline.predict(texts(items))
        out = np.expm1(raw) if self.log_target else raw
        return np.clip(out, 0.0, None)

    def __call__(self, item: dict) -> float:
        """Price of one item in dollars: the predictor hub.evaluate.evaluate calls."""
        return float(self.predict_many([item])[0])

    # --- inspection --------------------------------------------------------------
    @property
    def vocabulary(self) -> np.ndarray:
        return self.pipeline.named_steps["bag_of_words"].get_feature_names_out()

    def features(self, items: list[dict]):
        """The sparse matrix the regressor sees: one row per item, one column per word in the bag."""
        return self.pipeline.named_steps["bag_of_words"].transform(texts(items))

    # --- save / load -------------------------------------------------------------
    def save(self, folder: Path = config.SAVED_DIR) -> Path:
        """Write the trained model to saved/<name>.joblib."""
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / _file_name(self.name)
        joblib.dump(self, path, compress=3)
        print(f"✅ saved to {path} ({path.stat().st_size / 1e6:,.1f} MB)")
        return path

    @staticmethod
    def load(name: str, folder: Path = config.SAVED_DIR) -> "BagOfWordsRegressor":
        path = folder / _file_name(name)
        if not path.exists():
            script = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
            raise FileNotFoundError(f"no trained {name!r} in {folder}: run training/linear_regression/{script}*.py first")
        return joblib.load(path)                     # joblib = pickle: only load files this project saved itself

    def __repr__(self) -> str:
        return f"BagOfWordsRegressor({self.name!r}, {self.pipeline.named_steps['regressor']!r})"


# --- what goes in and what comes out (printed by every algorithm script) ------------------

def show_input(train: list[dict]) -> None:
    """One model input (item text) and its target (price), and the spread of the train prices."""
    y = prices(train)
    print(f"model input (item['{config.TEXT_FIELD}']):\n\n{train[0][config.TEXT_FIELD]}\n")
    print(f"target (item['price']): ${train[0]['price']:,.2f}")
    print(f"train prices: min ${y.min():,.2f} | median ${np.median(y):,.2f} | mean ${y.mean():,.2f} | max ${y.max():,.2f}\n")


def show_bag(model: BagOfWordsRegressor, train: list[dict]) -> None:
    """The bag of words the trained model uses, and what it sees for train[0]."""
    X = model.features(train)
    print(f"bag of words: {X.shape[0]:,} items x {X.shape[1]:,} words | {X.nnz / X.shape[0]:.1f} words per item on average")
    print("what the model sees for train[0]:", ", ".join(model.vocabulary[X[0].indices]), "\n")


def show_importance(model: BagOfWordsRegressor, top: int = 15) -> None:
    """The words a tree model splits on most (feature_importances_)."""
    importances = model.pipeline.named_steps["regressor"].feature_importances_
    order = importances.argsort()[::-1][:top]
    print("most useful words:", ", ".join(f"{model.vocabulary[i]} ({importances[i]:.3f})" for i in order), "\n")


def show_examples(model: BagOfWordsRegressor, test: list[dict], n: int = 5) -> None:
    """Input -> output on the first n test items."""
    print(f"input -> output on {n} test items:")
    for item in test[:n]:
        print(f"  {item['title'][:60]:<60} true ${item['price']:>8,.2f} | predicted ${model(item):>8,.2f}")
    print()

