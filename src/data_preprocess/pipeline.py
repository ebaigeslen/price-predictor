"""Run the whole pre-processing pipeline: curated products in, validated structured summaries out.

load curated -> batch files -> LLM batches -> clean -> validate -> lite -> save

Each step prints ✅ with a short summary. If a step fails, it prints ❌ with the step and the reason,
and the pipeline stops. Re-running is cheap: batch files and finished LLM results are kept, so only the
batches still missing are sent to OpenAI (none when all are done, and then no OPENAI_API_KEY is needed).
Publishing is NOT part of this: run data_preprocess.publish.publish() on the files in config.FINAL_DIR.
"""

import contextlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

from . import config
from .batch import all_done, batch_create, batch_run, load_items
from .clean import clean
from .validate import validate_records, validate_splits


class PipelineError(Exception):
    """A pipeline step failed; the message names the step and the reason."""


@dataclass
class PreprocessResult:
    train: list[dict]
    validation: list[dict]
    test: list[dict]
    lite_train: list[dict]
    lite_validation: list[dict]
    lite_test: list[dict]
    output_dir: Path

    def sizes(self) -> dict[str, int]:
        return {name: len(getattr(self, name)) for name in config.SPLIT_NAMES}


def make_lite(splits: dict[str, list[dict]]) -> list[list[dict]]:
    """The first config.LITE_SIZES records of each split (clean keeps the curated, stratified order)."""
    return [splits[s][: config.LITE_SIZES[s]] for s in config.SPLITS]


def save_splits(result: PreprocessResult) -> None:
    """Write each split as JSON Lines, replacing the files of an older run."""
    out = result.output_dir
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.jsonl"):
        old.unlink()
    for name in config.SPLIT_NAMES:
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for record in getattr(result, name):
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_splits(output_dir: Path = config.FINAL_DIR) -> dict[str, list[dict]]:
    """Read back the splits saved by run_pipeline, e.g. for publishing or training."""
    missing = [n for n in config.SPLIT_NAMES if not (output_dir / f"{n}.jsonl").exists()]
    if missing:
        raise FileNotFoundError(f"missing {', '.join(missing)} in {output_dir}: run data_preprocess.pipeline.run_pipeline first")
    return {
        name: [json.loads(line) for line in (output_dir / f"{name}.jsonl").open(encoding="utf-8") if line.strip()]
        for name in config.SPLIT_NAMES
    }


def run_pipeline(
    hf_config: str = config.HF_CONFIG,
    source: str = "hub",
    output_dir: Path = config.FINAL_DIR,
    overwrite_batches: bool = False,
    verbose: bool = False,
) -> PreprocessResult:
    """Pre-process the curated dataset and save the final splits to output_dir.

    hf_config: "full" or "lite" curated config.
    source: "hub" (config.HF_DATASET on Hugging Face) or "local" (data_curation/output/).
    overwrite_batches: rebuild the batch files and send every batch again (costs a full LLM run).
    verbose: also show the detailed output of each step (drop reasons, validation report).
    Raises PipelineError, after printing which step failed and why.
    """
    steps = 7

    def step(n: int, name: str, fn, summary, live: bool = False):
        print(f"[{n}/{steps}] {name} ...", end="\n" if live else " ", flush=True)
        buffer = io.StringIO()
        try:
            with contextlib.nullcontext() if live else contextlib.redirect_stdout(buffer):
                value = fn()
        except Exception as exc:
            print(f"\n❌ step {n}/{steps} '{name}' failed: {type(exc).__name__}: {exc}")
            if buffer.getvalue().strip():
                print(buffer.getvalue().rstrip())
            raise PipelineError(f"step {n}/{steps} '{name}' failed (reason printed above)") from None
        print(f"{'   ' if live else ''}✅ {summary(value)}")
        if verbose and buffer.getvalue().strip():
            print(buffer.getvalue().rstrip())
        return value

    items = step(1, "load curated", lambda: load_items(hf_config, source=source),
                 lambda v: f"{len(v):,} products from {source} ({hf_config})")
    curated_sizes = {s: sum(i["split"] == s for i in items) for s in config.SPLITS}

    files = step(2, "batch files", lambda: batch_create(items, overwrite=overwrite_batches),
                 lambda v: f"{len(v)} files in {config.INPUT_DIR.relative_to(config.ROOT)}/")

    def llm():
        if all_done():
            return "already"
        batch_run()                                          # blocks until done; interrupting it pauses
        if not all_done():
            raise RuntimeError("batches not finished (paused?): run the pipeline again to carry on")
        return "now"
    step(3, "LLM batches", llm, lambda v: f"all {len(files)} batches {'already ' if v == 'already' else ''}completed",
         live=not all_done())

    def clean_step():
        splits = clean()
        if not any(splits.values()):
            raise ValueError("no record survived cleaning")
        return splits
    splits = step(4, "clean", clean_step,
                  lambda v: " / ".join(f"{len(r):,}" for r in v.values()) + " records (train / validation / test)")

    def check():
        report = validate_records(splits, raise_on_error=True)
        if not validate_splits(splits, curated_sizes):
            raise ValueError("split report:")
        return report
    step(5, "validate", check, lambda r: f"{r['records']:,} records follow the format, splits passed every check")

    lite = step(6, "lite", lambda: make_lite(splits),
                lambda v: " / ".join(f"{len(s):,}" for s in v) + " (lite train / validation / test)")

    result = PreprocessResult(*(splits[s] for s in config.SPLITS), *lite, output_dir=Path(output_dir))
    step(7, "save", lambda: save_splits(result), lambda _: f"{len(config.SPLIT_NAMES)} files written to {result.output_dir}")
    return result
