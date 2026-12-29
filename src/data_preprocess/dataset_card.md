# Amazon Price Predictor (pre-processed)

Amazon products with their prices, each rewritten by an LLM into a **short, fixed-format summary**
(title, category, brand, one-sentence description and details), for **predicting a product's price
from its description**.

Built from the curated dataset [`{source}`](https://huggingface.co/datasets/{source}), which comes from
the product metadata of [McAuley-Lab/Amazon-Reviews-2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023).

## Quick start

```python
from datasets import load_dataset

full = load_dataset("{repo_id}")            # default config
lite = load_dataset("{repo_id}", "lite")    # small copy for quick experiments

row = full["test"][0]
print(row["text"], "->", row["price"])
```

## Dataset structure

### Configs and splits

| Config | train | validation | test |
|---|---:|---:|---:|
{config_table}

`lite` is the first part of each `full` split, in the same stratified order as the curated dataset, so it
keeps the mix of categories and prices. Train, validation and test are the curated splits: a product
stays in the split it was curated into.

### Fields

| Field | Type | Description |
|---|---|---|
| `title` | string | Short, rewritten product title |
| `category` | string | Category written by the LLM (e.g. Electronics) |
| `brand` | string | Brand; `Generic` when unknown |
| `description` | string | One-sentence description |
| `details` | string | One sentence on the features |
| `text` | string | The five fields above as `Title: ...\nCategory: ...\nBrand: ...\nDescription: ...\nDetails: ...` |
| `price` | float64 | Price in US dollars: the **target** (copied from the curated dataset, never seen by the LLM) |

### Example

```json
{example}
```

## Statistics (full config, all splits)

| | |
|---|---:|
| Products | {total:,} |
| LLM categories / brands | {n_categories:,} / {n_brands:,} |
| Brand `Generic` | {generic:.1%} |
| Price min / median / mean / max | ${price_min:,.2f} / ${price_median:,.2f} / ${price_mean:,.2f} / ${price_max:,.2f} |
| `text` length median / mean (characters) | {len_median:,.0f} / {len_mean:,.0f} |

Most common categories: {top_categories}.

## Pre-processing

1. **Summarise:** every curated product's text was sent to `{model}` (OpenAI Batch API, temperature 0) with
   this system prompt:

   ```
{system_prompt}
   ```

2. **Clean:** failed requests and answers that do not follow the five-field format were dropped (missing,
   empty or repeated fields, placeholders such as `N/A`, fields that are too long: {max_chars} characters).
   Free text around the fields, markdown, list markers and quotes were removed, and **prices and part /
   model numbers the LLM copied in anyway were deleted**, so the text does not leak the answer. An unknown
   brand becomes `Generic`.
3. **Validate:** every record has the five fields in order with no missing values, `text` matches the fields,
   prices are inside the curated range, **no summary appears in more than one split**, and every split
   kept at least {min_kept:.0%} of its curated products.

## Intended use

- Training and comparing models that predict a price from a product description
  (classical regression on the text, embeddings, fine-tuned language models)

Use `test` only for the final score; tune on `validation`.

## Limitations and biases

- The summaries are LLM-written: they can drop details that matter for price or, rarely, invent them.
- `category` is the LLM's own label, not the Amazon category file the product came from.
- Prices are a single snapshot from the source data and the curated dataset is balanced, so the price
  distribution is not Amazon's real one (see the curated dataset's card).

## License and citation

Derived from Amazon Reviews 2023; use is subject to the terms of the
[source dataset](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023). Please cite it:

```bibtex
@article{{hou2024bridging,
  title   = {{Bridging Language and Items for Retrieval and Recommendation}},
  author  = {{Hou, Yupeng and Li, Jiacheng and He, Zhankui and Yan, An and Chen, Xiusi and McAuley, Julian}},
  journal = {{arXiv preprint arXiv:2403.03952}},
  year    = {{2024}}
}}
```
