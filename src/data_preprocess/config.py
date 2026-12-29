"""Every constant used by the pre-processing step, in one place."""

from pathlib import Path

# --- Paths -------------------------------------------------------------------
ROOT = Path(__file__).parent
BATCH_DIR = ROOT / "batch"
INPUT_DIR = BATCH_DIR / "input"                     # batch_create writes batch_000.jsonl, batch_001.jsonl, ... here
OUTPUT_DIR = BATCH_DIR / "output"                   # batch_fetch saves the LLM results here (same file names)
CLEAN_DIR = BATCH_DIR / "clean"                     # clean writes train.jsonl / validation.jsonl / test.jsonl here
FINAL_DIR = ROOT / "output"                         # run_pipeline saves the final splits here (publish reads them)
ITEMS_FILE = BATCH_DIR / "items.jsonl"              # id -> split, price, category, so results can be joined back
STATE_FILE = BATCH_DIR / "state.json"               # which batch was sent where, and its status
ERROR_FILE = BATCH_DIR / "last_error.txt"           # the last error OpenAI gave batch_run
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"

# --- Source dataset ----------------------------------------------------------
HF_DATASET = "ebaixcode/amazon-price-predictor"
HF_CONFIG = "full"                                  # "lite" for a quick, cheap run (4,800 items)
SPLITS = ("train", "validation", "test")
CURATED_DIR = ROOT.parent / "data_curation" / "output"   # run_pipeline(source="local") reads the curated splits here

# --- Batching ----------------------------------------------------------------
BATCH_SIZE = 1_000                                  # items per jsonl file

# --- LLM -----------------------------------------------------------------------
OPENAI_MODEL = "gpt-4o-mini"                        # OpenAI Batch API: 50% cheaper than live calls, done within 24h
OPENAI_TIMEOUT = 600                                # seconds per API call (a 2 MB upload can be slow)
OPENAI_MAX_RETRIES = 5                              # retries per API call on network errors / 429 / 5xx
POLL_SECONDS = 60                                   # batch_run checks the running batch this often
RETRY_WAIT_SECONDS = 120                            # pause before resending a failed batch or after a 429
MAX_ATTEMPTS = 3                                    # a batch that fails this many times stops batch_run
MAX_TOKENS = 200
TEMPERATURE = 0.0

SYSTEM_PROMPT = (
    "Create a concise description of a product. Respond only in this format:\n"
    "Title: Rewritten short precise title\n"
    "Category: eg Electronics\n"
    "Brand: Brand name\n"
    "Description: 1 sentence description\n"
    "Details: 1 sentence on features\n"
    "Do not include part numbers, model numbers or prices. If the brand is unknown, write Generic."
)

FIELDS = ("Title", "Category", "Brand", "Description", "Details")   # the output, in this order

# --- Cleaning / validation ---------------------------------------------------
PLACEHOLDERS = {"", "n/a", "na", "none", "null", "unknown", "not specified", "not available", "-", "..."}
MAX_FIELD_CHARS = {"Title": 120, "Category": 40, "Brand": 50, "Description": 400, "Details": 400}

# --- Final splits (run_pipeline) ----------------------------------------------
SPLIT_NAMES = ("train", "validation", "test", "lite_train", "lite_validation", "lite_test")
LITE_SIZES = {"train": 4_000, "validation": 400, "test": 400}  # first records of each split (same as data curation)
MIN_KEPT = 0.95                                     # a split fails validation if fewer than 95% of its curated
                                                    # products survive cleaning (the LLM or the parser went wrong)

# --- Publishing (Hugging Face) ---------------------------------------------
HF_DATASET_NAME = "amazon-price-predictor-preprocessed"   # <your username>/<this> unless .env sets HF_PREPROCESSED_REPO
HF_REPO_ENV = "HF_PREPROCESSED_REPO"
HF_PRIVATE = True
