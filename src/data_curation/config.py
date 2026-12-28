"""Every constant used by the data pipeline, in one place."""

from pathlib import Path

# --- Paths -------------------------------------------------------------------
RAW_DIR = Path(__file__).parent / "raw"             # where the raw meta_*.jsonl files are
OUTPUT_DIR = Path(__file__).parent / "output"       # where run_pipeline saves the final splits (publish reads them)

# --- Categories --------------------------------------------------------------
CATEGORIES = sorted(                                # every category that has a raw file (34)
    p.stem.removeprefix("meta_").replace("_", " ") for p in RAW_DIR.glob("meta_*.jsonl")
)                                                   # Subscription Boxes / Magazine Subscriptions have no prices -> 0 kept

# --- Cleaning ----------------------------------------------------------------
MIN_PRICE = 0.50                                    # drop products cheaper than this
MAX_PRICE = 999.49                                  # drop products more expensive than this
MIN_CHARS = 400                                     # drop products with too little text (600 lost 30-50% of the small categories)
MAX_CHARS_PER_FIELD = 3_000                         # cut each text field (description, features) to this length
MAX_CHARS_TOTAL = 4_000                             # cut the final combined text to this length
REMOVE_DETAIL_KEYS = [                              # junk fields to delete from details
    "Part Number",
    "Best Sellers Rank",
    "Batteries Included?",
    "Batteries Required?",
    "Item model number",
]

# --- Balancing ---------------------------------------------------------------
SAMPLE_SIZE = 40_000                                # products to keep (~29% of the 135,838 left after dedupe):
                                                    # small enough that every big category can be evened out
                                                    # (it uses ~27% of its products), big enough to train on
PRICE_BINS = 10                                     # log-price bins from MIN_PRICE to MAX_PRICE, used to even out prices
LENGTH_BINS = 6                                     # text-length bins from MIN_CHARS to MAX_CHARS_TOTAL
PRICE_FLATTEN = 1.5                                 # 0 = keep natural prices; higher = crowded price bins picked less
                                                    # (1.5: over $200 2.8% -> 8%, under $50 84% -> 68%; 2.0 hollows out $10-$20)
LENGTH_FLATTEN = 0.5                                # same for text length; mild, so short-text categories keep their style
                                                    # every category gets an equal share of SAMPLE_SIZE (see balance.category_quotas)

# --- Splitting ---------------------------------------------------------------
VALIDATION_SIZE = 2_000                             # 5% of SAMPLE_SIZE, for tuning (~60 per category)
TEST_SIZE = 2_000                                   # 5% of SAMPLE_SIZE, only for the final score
                                                    # train gets the rest: 40,000 - 2,000 - 2,000 = 36,000

# --- Lite (quick experiments) ------------------------------------------------
LITE_TRAIN_SIZE = 4_000                             # first products of each split (~10%); still covers
LITE_VALIDATION_SIZE = 400                          # every category and price range because the splits
LITE_TEST_SIZE = 400                                # are in stratified order (see split.stratified_order)

# --- Publishing (Hugging Face) ---------------------------------------------
HF_DATASET_NAME = "amazon-price-predictor"          # repo name; pushed to <your username>/<this> unless .env sets HF_DATASET_REPO
HF_PRIVATE = True                                   # create the dataset repo as private (only you can see it)

# --- Randomness --------------------------------------------------------------
SEED = 42                                           # makes random steps (shuffles) give the same result every run
