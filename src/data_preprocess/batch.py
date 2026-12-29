"""Send the curated products to OpenAI (Batch API) and collect a structured summary of each.

    items = load_items()        # curated dataset from the Hub, each product with an id
    batch_create(items)         # batch/input/batch_000.jsonl ... one file per 1,000 items
    batch_run()                 # sends the files ONE AT A TIME: the next goes only when the previous one finished
    batch_fetch()               # status of every batch; downloads finished results to batch/output/

Sending one batch at a time keeps the queued tokens under OpenAI's batch limit, so batches are not
rejected (token_limit_exceeded). batch_run can be stopped (interrupt the cell) and run again at any
time: it carries on from where it stopped, using batch/state.json.
"""

import json
import os
import time

from datasets import load_dataset
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError

from . import config

FINAL = {"completed", "failed", "expired", "cancelled"}          # batch statuses that will not change any more
RESUBMIT = {"failed", "expired", "cancelled"}                    # sent again (up to config.MAX_ATTEMPTS times)


# --- Items -------------------------------------------------------------------

def _load_curated(source: str, hf_config: str) -> tuple[dict[str, list[dict]], str]:
    """{split: rows} of the curated dataset, and a label saying where it came from."""
    if source == "hub":
        load_dotenv(config.ENV_FILE, override=True)
        dataset = load_dataset(config.HF_DATASET, hf_config, token=os.getenv("HF_TOKEN") or None)
        return {split: list(dataset[split]) for split in config.SPLITS}, f"{config.HF_DATASET} ({hf_config})"
    if source == "local":
        prefix = "lite_" if hf_config == "lite" else ""
        files = {split: config.CURATED_DIR / f"{prefix}{split}.jsonl" for split in config.SPLITS}
        missing = [p.name for p in files.values() if not p.exists()]
        if missing:
            raise FileNotFoundError(f"missing {', '.join(missing)} in {config.CURATED_DIR}: run the data curation pipeline first")
        rows = {split: [json.loads(line) for line in p.open(encoding="utf-8") if line.strip()] for split, p in files.items()}
        return rows, f"{config.CURATED_DIR} ({hf_config})"
    raise ValueError(f"source must be 'hub' or 'local', not {source!r}")


def load_items(hf_config: str = config.HF_CONFIG, source: str = "hub") -> list[dict]:
    """Load the curated dataset and give every product an id (0, 1, 2, ... across train, validation, test).

    source="hub" downloads config.HF_DATASET; source="local" reads the files in data_curation/output/.
    """
    curated, label = _load_curated(source, hf_config)
    items = [
        {"id": i, "split": split, **row}
        for i, (split, row) in enumerate((split, row) for split in config.SPLITS for row in curated[split])
    ]
    if not items:
        raise ValueError(f"the curated dataset {label} is empty")
    print(f"{len(items):,} items loaded from {label}: "
          + ", ".join(f"{s} {sum(i['split'] == s for i in items):,}" for s in config.SPLITS))
    return items


def _request(item: dict) -> dict:
    """One line of an OpenAI batch file."""
    return {
        "custom_id": str(item["id"]),
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": config.OPENAI_MODEL,
            "messages": [
                {"role": "system", "content": config.SYSTEM_PROMPT},
                {"role": "user", "content": item["text"]},
            ],
            "max_tokens": config.MAX_TOKENS,
            "temperature": config.TEMPERATURE,
        },
    }


# --- State (which file was sent, and how it went) ----------------------------------

def _load_state() -> dict:
    return json.loads(config.STATE_FILE.read_text(encoding="utf-8")) if config.STATE_FILE.exists() else {}


def _save_state(state: dict) -> None:
    config.STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def _input_files() -> list:
    return sorted(config.INPUT_DIR.glob("batch_*.jsonl"))


def _log_error(message: str) -> None:
    """Print an error and keep it in batch/last_error.txt (survives a lost notebook output)."""
    print(message)
    with config.ERROR_FILE.open("a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n")


# --- batch_create --------------------------------------------------------------

def _write_items(items: list[dict]) -> None:
    """batch/items.jsonl (id, split, price, category), so the LLM results can be joined back to the prices."""
    config.BATCH_DIR.mkdir(parents=True, exist_ok=True)
    with config.ITEMS_FILE.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps({k: item[k] for k in ("id", "split", "price", "category")}) + "\n")


def batch_create(items: list[dict], batch_size: int = config.BATCH_SIZE, overwrite: bool = False) -> list:
    """Write one jsonl file per batch_size items to batch/input/.

    If the files already exist they are kept (so a re-run does not lose batch_run's progress);
    pass overwrite=True to rebuild them and start the batches again from scratch.
    Kept files must hold exactly these items (checked), else it raises. Also writes batch/items.jsonl.
    """
    if _input_files() and not overwrite:
        texts = {str(i["id"]): i["text"] for i in items}
        requests = [json.loads(line) for p in _input_files() for line in p.open(encoding="utf-8") if line.strip()]
        stale = [r["custom_id"] for r in requests if texts.get(r["custom_id"]) != r["body"]["messages"][-1]["content"]]
        if stale or len(requests) != len(items):
            raise ValueError(f"the batch files in {config.INPUT_DIR} do not match the loaded items "
                             f"({len(requests):,} requests, {len(items):,} items, {len(stale):,} with other text): "
                             "another dataset / config? Pass overwrite=True to rebuild them (resets the batch progress)")
        print(f"{len(_input_files())} batch files already in {config.INPUT_DIR}: kept "
              "(batch_create(items, overwrite=True) rebuilds them and resets the progress)")
        _write_items(items)
        return _input_files()

    config.INPUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in _input_files():
        old.unlink()
    config.STATE_FILE.unlink(missing_ok=True)

    _write_items(items)
    paths = []
    for n, start in enumerate(range(0, len(items), batch_size)):
        path = config.INPUT_DIR / f"batch_{n:03d}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for item in items[start:start + batch_size]:
                f.write(json.dumps(_request(item), ensure_ascii=False) + "\n")
        paths.append(path)
    print(f"{len(paths)} batch files ({batch_size:,} items each) written to {config.INPUT_DIR}")
    return paths


# --- OpenAI ------------------------------------------------------------------------

def _client() -> OpenAI:
    load_dotenv(config.ENV_FILE, override=True)                   # .env wins over an empty/old variable in the kernel
    if not os.getenv("OPENAI_API_KEY", "").strip():
        raise RuntimeError(f"OPENAI_API_KEY is missing: add it to {config.ENV_FILE}")
    return OpenAI(timeout=config.OPENAI_TIMEOUT, max_retries=config.OPENAI_MAX_RETRIES)


def _submit(client: OpenAI, path) -> dict:
    with path.open("rb") as f:
        uploaded = client.files.create(file=f, purpose="batch")
    batch = client.batches.create(input_file_id=uploaded.id, endpoint="/v1/chat/completions", completion_window="24h")
    return {"batch_id": batch.id, "input_file_id": uploaded.id, "status": batch.status}


def _download(client: OpenAI, file_id: str, path) -> None:
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path.write_bytes(client.files.content(file_id).read())


def _refresh(client: OpenAI, state: dict) -> None:
    """Update every unfinished batch from OpenAI; download the results of the ones that completed."""
    for name, info in state.items():
        if info["status"] in FINAL and (info["status"] != "completed" or info.get("output_file")):
            continue
        batch = client.batches.retrieve(info["batch_id"])
        info["status"] = batch.status
        info["counts"] = batch.request_counts.model_dump() if batch.request_counts else {}
        if batch.errors and batch.errors.data:
            info["errors"] = [f"{e.code}: {e.message}" for e in batch.errors.data]
        if batch.status == "completed" and batch.output_file_id:
            _download(client, batch.output_file_id, config.OUTPUT_DIR / name)
            info["output_file"] = name
        if batch.status in FINAL and batch.error_file_id:
            _download(client, batch.error_file_id, config.OUTPUT_DIR / name.replace(".jsonl", ".errors.jsonl"))
    _save_state(state)


# --- batch_run -------------------------------------------------------------------

def all_done() -> bool:
    """True when every batch file has completed and its results are in batch/output/."""
    state, files = _load_state(), _input_files()
    return bool(files) and all(
        state.get(p.name, {}).get("status") == "completed" and (config.OUTPUT_DIR / p.name).exists() for p in files
    )


def batch_run(poll_seconds: int = config.POLL_SECONDS) -> dict:
    """Send the batch files to OpenAI one at a time and wait for each to finish before sending the next.

    - a batch that fails or expires (e.g. token_limit_exceeded) is sent again after a pause, up to config.MAX_ATTEMPTS
    - when OpenAI answers 429 (rate limit), it waits and tries again; with no credit (insufficient_quota) it stops
    Interrupt the cell to pause; run batch_run() again to carry on.
    """
    client = _client()
    state = _load_state()
    files = _input_files()
    if not files:
        raise FileNotFoundError(f"no batch files in {config.INPUT_DIR}: run batch_create(items) first")

    try:
        while True:
            _refresh(client, state)
            active = [n for n, i in state.items() if i["status"] not in FINAL]
            failed = [n for n, i in state.items() if i["status"] in RESUBMIT]
            for name in failed:
                if state[name].get("attempts", 1) >= config.MAX_ATTEMPTS:
                    raise RuntimeError(f"{name} failed {config.MAX_ATTEMPTS} times: {state[name].get('errors')}. "
                                       f"Fix the cause, delete its entry in {config.STATE_FILE}, then run batch_run() again")
            todo = failed + [p.name for p in files if p.name not in state]
            done = sum(i["status"] == "completed" for i in state.values())

            if not active and not todo:
                print(f"all {len(files)} batches completed")
                return state

            if active:                                            # one at a time: wait for the running batch
                c = state[active[0]].get("counts", {})
                print(f"{time.strftime('%H:%M:%S')} {active[0]} {state[active[0]]['status']} "
                      f"{c.get('completed', 0)}/{c.get('total', '?')} | {done}/{len(files)} batches done")
                time.sleep(poll_seconds)
                continue

            name = todo[0]
            previous = state.get(name)
            if previous:                                          # a failed batch: give the token limit time to clear
                _log_error(f"{name} {previous['status']} ({'; '.join(previous.get('errors', []))}): "
                           f"sending again in {config.RETRY_WAIT_SECONDS}s")
                time.sleep(config.RETRY_WAIT_SECONDS)
            try:
                info = _submit(client, config.INPUT_DIR / name)
            except RateLimitError as exc:
                if "quota" in str(exc).lower():
                    _log_error(f"{name}: OpenAI has no credit left ({exc}). Add credit, then run batch_run() again")
                    raise
                _log_error(f"{name}: rate limited ({exc}): trying again in {config.RETRY_WAIT_SECONDS}s")
                time.sleep(config.RETRY_WAIT_SECONDS)
                continue
            except Exception as exc:
                _log_error(f"{name}: could not be sent ({type(exc).__name__}: {exc})")
                raise
            info["attempts"] = previous.get("attempts", 1) + 1 if previous else 1
            state[name] = info
            _save_state(state)
            print(f"{time.strftime('%H:%M:%S')} {name} sent as {info['batch_id']} ({done}/{len(files)} batches done)")
    except KeyboardInterrupt:
        _save_state(state)
        print("paused: run batch_run() again to carry on (a batch already sent keeps running on OpenAI)")
        return state


# --- batch_fetch -------------------------------------------------------------------

def batch_fetch(show_first: bool = True) -> dict:
    """Check every batch; save finished results to batch/output/. Prints a status table and the first result."""
    state = _load_state()
    if not state:
        print("no batches sent yet: run batch_run()")
        return state
    _refresh(_client(), state)

    print(f"{'file':<18}{'status':<13}{'done':>7}{'failed':>8}{'total':>7}")
    for name, info in state.items():
        c = info.get("counts", {})
        print(f"{name:<18}{info['status']:<13}{c.get('completed', ''):>7}{c.get('failed', ''):>8}{c.get('total', ''):>7}"
              + (f"   {info['errors'][0]}" if info.get("errors") else ""))
    statuses = [i["status"] for i in state.values()]
    print(f"\n{statuses.count('completed')}/{len(_input_files())} batches completed")

    if show_first:
        first = first_result()
        if first:
            print(f"\nfirst result (item {first['custom_id']}):\n{first['content']}")
    return state


def load_output() -> list[dict]:
    """Every raw result line in batch/output/ (OpenAI batch output format)."""
    rows = []
    for path in sorted(config.OUTPUT_DIR.glob("batch_*.jsonl")):
        if path.name.endswith(".errors.jsonl"):
            continue
        rows += [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    return rows


def content_of(row: dict) -> str | None:
    """The LLM's text in one output line, or None if the request failed."""
    try:
        return row["response"]["body"]["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None


def first_result() -> dict | None:
    """The first finished result: {"custom_id": ..., "content": ...}."""
    for row in load_output():
        if (content := content_of(row)) is not None:
            return {"custom_id": row["custom_id"], "content": content}
    return None
