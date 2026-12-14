# DATA304 review-to-product retrieval

Both retrieval methods use the official product catalog and process all five reviews per query locally on CPU. Neither method sends data to an external API.

## Reproduce

1. Download the [official release archive](https://drive.google.com/file/d/1vtGQnMpvHH_mGBs_fZvIOKK5yrLA5K0Q/view?usp=sharing) and extract it. The data directory passed below must directly contain `catalog.json`, `train_gold.json`, and `test_queries.json`.
2. Create a clean Python environment. This run used CPython 3.14.2 on Windows and the CPU build of PyTorch 2.15.0. From the directory containing this README, run the following commands, adjusting the data path and student ID as needed.

```shell
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python bm25.py --data-dir ./project_release --output-dir ./results --student-id 2022320030
python tfidf.py --data-dir ./project_release --output-dir ./results --student-id 2022320030
```

Run either Python command independently with `utils.py` in the same folder. Both scripts share data loading, seeding, tokenization, validation splits, ranking, evaluation and CSV export through `utils.py`. BM25 writes to `results/`. Weighted TF-IDF writes to `results/tfidf/`.

## Experiments

| Method | Local Recall@10 | Local Recall@50 | Kaggle public Recall@10 |
|---|---:|---:|---:|
| BM25 | 20.90% | 37.60% | 0.22701 |
| TF-IDF over all fields | 40.30% | 63.25% | — |
| TF-IDF with a separate title and store score | 44.75% | 67.90% | — |
| TF-IDF with title, store and extra query IDF weight | 45.10% | 67.95% | — |

The public BM25 score was recorded after the first submission. The other scores use the same 2,000 validation queries and all 50,000 candidates. We used this split to choose the TF-IDF settings.

### Why score the title and store separately?

For 1,890 of 2,000 queries, the average token count of BM25's top ten products exceeded the correct product's token count. For the 684 queries whose correct product had fewer than 150 tokens across all fields, BM25 found 44 correct products in the top ten. Weighted TF-IDF found 309. This suggested testing length normalization and giving short identifying fields their own score.

Each product has two vectors, one for all fields and one for title and store. Both use the full catalog's document frequencies. For each term with positive count, we multiply `1 + log(count)` by `log((N + 1) / (df + 0.5))`. We normalize each vector to unit length. The query concatenates the five reviews and raises the IDF factor to `QUERY_IDF_POWER` before normalization. The final score is the full-text cosine similarity plus `TITLE_WEIGHT` times the title and store cosine similarity.

The three TF-IDF rows use `(TITLE_WEIGHT, QUERY_IDF_POWER)` of `(0, 1)`, `(0.6, 1)` and `(0.6, 1.5)` respectively. The last pair is the default. Adding the separate title and store score gained 89 hits. Increasing the query IDF exponent gained 50 hits and lost 43, for a net increase of seven.

### BM25 and common validation split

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
| `metrics.json` | Validation counts, scores and retrieval settings. BM25 also logs hashes of the inputs, split and submission. |

Running the script again with the same release, environment, and student ID recreates the artifacts. Use a different output directory to compare two runs. The generated files contain IDs and aggregate metrics and omit all review text. For a Kaggle upload, set the team name to the assigned User ID from the course roster.
