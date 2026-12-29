"""Constants shared by every algorithm in this family: the bag of words and the target.

Each algorithm script (linear_regression.py, random_forest.py, xgboost_model.py) keeps its own model settings."""

from pathlib import Path

# --- Paths -------------------------------------------------------------------
SAVED_DIR = Path(__file__).parent / "saved"         # trained models (<name>.joblib), git-ignored

# --- Bag of words ------------------------------------------------------------
TEXT_FIELD = "text"                                 # the input: "Title: ...\nCategory: ...\nBrand: ...\n..."
MAX_FEATURES = 2_000                                # vocabulary: the most frequent words / word pairs
NGRAM_RANGE = (1, 2)                                # single words and pairs of words ("power bank")
MIN_DF = 3                                          # ignore words in fewer than 3 products (typos, codes)
STOP_WORDS = "english"                              # ignore "the", "and", "with", ...
BINARY = True                                       # 1 if the word is there (repeats in a summary add little)

# --- Target ------------------------------------------------------------------
LOG_TARGET = True                                   # train on log(1 + price), predict exp(...) - 1:
                                                    # prices run from $0.50 to $999, so a $10 miss on a $20
                                                    # item weighs as much as a $500 miss on a $1,000 one

SEED = 42                                           # same randomness every run
