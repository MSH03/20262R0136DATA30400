# DATA304 local BM25 baseline

This is the first retrieval experiment for the Fall 2026 review-to-product project. It uses the official product catalog and processes the five reviews of each query locally. All model inputs come from the supplied data. Retrieval runs on CPU and makes zero external API calls.

## Reproduce

1. Download the [official release archive](https://drive.google.com/file/d/1vtGQnMpvHH_mGBs_fZvIOKK5yrLA5K0Q/view?usp=sharing) and extract it. The data directory passed below must directly contain `catalog.json`, `train_gold.json`, and `test_queries.json`.
2. Create a clean Python environment. This run used CPython 3.14.2 on Windows and the CPU build of PyTorch 2.15.0. From the directory containing this README, run the following commands, adjusting the data path and student ID as needed.

```shell
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python bm25.py --data-dir ./project_release --output-dir ./results --student-id 2022320030
```

## Retrieval and validation

- `build_index` counts words with Python's `Counter` and stores the matching product positions and BM25 scores for each word. `search` adds those scores for the distinct words in five reviews, sorts the products by total score, and returns the requested number of IDs.
- Each catalog document concatenates the title, store, features, and description. The tokenizer decodes HTML entities, strips HTML tags, applies Unicode case folding, and splits on non-alphanumeric characters and underscores. There is no stemming or external stop-word list.
- Each query combines the five review texts. Every distinct query term contributes once. For each matching term, the score is `log(1 + (N - df + 0.5) / (df + 0.5)) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / avg_length))`. Here `tf` is the frequency in the catalog document, `df` is the number of catalog documents containing that term, `k1 = 1.2`, and `b = 0.75`. Equal scores are ordered by ascending product ID.
- The split samples 10% of the sorted distinct labeled product IDs with Python seed 42. All review groups for a product stay in the same partition. The full 50,000-product catalog is searchable for both validation and test queries. BM25 derives vocabulary and term statistics from the catalog. It does not fit on labeled pairs. Keep the training partition for later supervised comparisons.
- Local Recall@10 is the number of validation queries with the correct product in the top 10 divided by all validation queries. Recall@50 measures candidate coverage for later reranking. Test queries have hidden labels and receive an official score through Kaggle.

On the fixed validation split, the baseline retrieved 418 of 2,000 correct products in the top 10 (20.90%) and 752 in the top 50 (37.60%).

## Output files

| File in `results/` | Contents |
|---|---|
| `2022320030_final.csv` | Kaggle upload. Matches the column layout and test query order in the official dummy notebook. |
| `split.csv` | One row per labeled query with its product ID and its training or validation assignment. |
| `validation_predictions.csv` | Validation query IDs, gold product IDs, gold rank if it is in the top 50, and the ten predicted IDs. An empty rank means the gold product was outside the first 50. |
| `metrics.json` | Validation counts and scores, settings, input hashes, and the hashes of the split and submission. |

Running the script again with the same release, environment, and student ID recreates the artifacts. Use a different output directory to compare two runs. The generated files contain IDs and aggregate metrics and omit all review text. For a Kaggle upload, set the team name to the assigned User ID from the course roster.
