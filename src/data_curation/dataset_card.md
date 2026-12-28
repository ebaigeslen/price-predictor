# Amazon Price Predictor

Product descriptions from Amazon with their prices, cleaned, de-duplicated and balanced for
**predicting a product's price from its text** (regression, or fine-tuning a language model to
answer "How much does this cost?").

Built from the product metadata of
[McAuley-Lab/Amazon-Reviews-2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023).

## Quick start

```python
from datasets import load_dataset

full = load_dataset("{repo_id}")            # default config
lite = load_dataset("{repo_id}", "lite")    # small copy for quick experiments
```

Download every file to a local folder:

```bash
hf download {repo_id} --repo-type dataset --local-dir ./amazon-price-predictor
```

## Dataset structure

### Configs and splits

| Config | train | validation | test |
|---|---:|---:|---:|
{config_table}

`lite` is the first part of each `full` split and has the same mix of categories, prices and
lengths. A lite split only contains products from the full split of the same name.

### Fields

| Field | Type | Description |
|---|---|---|
| `title` | string | Product title |
| `category` | string | Amazon category the product came from |
| `price` | float64 | Price in US dollars: the **target** |
| `text` | string | Title + description + features + details, cleaned ({min_chars:,} to {max_chars:,} characters) |
| `weight_lbs` | float64, nullable | Weight in pounds parsed from the details; null when unknown ({weight_missing:.0%} of products) |

### Example

```json
{example}
```

## Statistics (full config, all splits)

| | |
|---|---:|
| Products | {total:,} |
| Categories | {n_categories} |
| Price min / median / mean / max | ${price_min:,.2f} / ${price_median:,.2f} / ${price_mean:,.2f} / ${price_max:,.2f} |
| Under $50 / over $200 | {under_50:.0%} / {over_200:.1%} |
| Text length median / mean (characters) | {len_median:,.0f} / {len_mean:,.0f} |

Products per category:

| Category | Products |
|---|---:|
{category_table}

## Curation

1. **Source:** the first 10,000 products of each category file of Amazon Reviews 2023 (metadata only, no reviews).
2. **Clean:** dropped products with no price, a price outside ${min_price:,.2f} to ${max_price:,.2f}, or fewer than
   {min_chars:,} characters of text. `text` joins title, description, features and details; whitespace is
   squashed, uninformative detail keys are removed ({removed_keys}), product codes such as `B07XJ8C8F5` are
   deleted, each field is cut to {max_field:,} characters and the total to {max_chars:,}.
3. **De-duplicate:** repeated titles, then repeated texts, are removed.
4. **Balance:** {sample_size:,} products are drawn without repeats. Every category gets an equal share
   (smaller categories are kept whole), and inside each category crowded price and length ranges are drawn
   less often (strength {price_flatten} for price, {length_flatten} for length), so expensive products
   are not drowned out by cheap ones.
5. **Split:** products are sorted by category, price and length and dealt out evenly, so train, validation and
   test share the same distribution.
6. **Validate:** no missing values, prices and lengths within range, known categories, **no title in more than
   one split**, exact split sizes, validation and test average prices within 10% of train.

Random steps use seed {seed}, so the pipeline rebuilds the same dataset.

## Intended use

- Training and evaluating models that predict a price from a product description
- Fine-tuning and benchmarking language models on a numeric, text-grounded task

Use `test` only for the final score; tune on `validation`.

## Limitations and biases

- **Prices** are a single snapshot from the source data and may be outdated, discounted or third-party
  seller prices. Prices over ${max_price:,.0f} are excluded.
- **Balancing changes the distribution:** expensive products and small categories are over-represented
  compared with Amazon. Do not read the price distribution as Amazon's real one.
- **Small categories** (e.g. Gift Cards, Amazon Fashion, All Beauty) have fewer products than the rest,
  because they had fewer usable products.
- **Text** comes from seller listings: it can be promotional, repetitive, or in a mix of languages.
- Kindle Store, Books and Software prices depend a lot on things the text does not say (format, edition).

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
