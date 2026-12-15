# DATA304 review-to-product retrieval

Each method ranks all 50,000 official products for a group of five reviews. BM25 and TF-IDF use the CPU. Dense retrieval uses a local copy of E5 on the GPU. The hybrid method combines the two similarity scores. All review processing runs on the machine executing the scripts.

## Reproduce

1. Download the [official release archive](https://drive.google.com/file/d/1vtGQnMpvHH_mGBs_fZvIOKK5yrLA5K0Q/view?usp=sharing) and extract it. The data directory passed below must directly contain `catalog.json`, `train_gold.json`, and `test_queries.json`.
2. Keep `utils.py` next to the retrieval script. Run the command for the method you want to reproduce, adjusting the data path and student ID as needed.

### BM25 and TF-IDF

The CPU runs used CPython 3.14.2 on Windows with PyTorch 2.15.0 in a clean environment.

```shell
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python bm25.py --data-dir ./project_release --output-dir ./results --student-id 2022320030
python tfidf.py --data-dir ./project_release --output-dir ./results --student-id 2022320030
```

### Dense retrieval

The measured run used Windows, Python 3.12.16, PyTorch 2.9.1+rocm7.2.1, NumPy 2.5.4 and a Radeon RX 9070 XT. On SageMaker, use the GPU build of PyTorch in `conda_pytorch`. Install the encoder packages in the GPU environment. Keep its existing PyTorch installation.

```shell
python -m pip install transformers==4.49.0 tokenizers==0.21.4 huggingface-hub==0.36.0
python dense.py --data-dir ./project_release --output-dir ./results --student-id 2022320030
```

The script downloads [intfloat/e5-base](https://huggingface.co/intfloat/e5-base/tree/b533fe4636f4a2507c08ddab40644d20b0006d6a) at a fixed revision. Section 5.1 of the [E5 paper](https://arxiv.org/pdf/2212.03533) lists MS MARCO passage ranking, Natural Questions and NLI as the supervised fine-tuning datasets. The dense baseline uses the released weights without further training.

### Hybrid retrieval

For a complete run from the repository root, use the GPU environment above with SciPy and scikit-learn installed. The script regenerates all three intermediate vector files from the release and model, then uses them for hybrid ranking.

```shell
python -m pip install scipy==1.17.1 scikit-learn==1.8.0
bash run_hybrid.sh --data-dir ./project_release --output-dir ./results --student-id 2022320030
```

If `dense.py` has already finished on the same data, run only the second command. This is how we reused GPU outputs in the CPU environment described above.

```shell
python hybrid.py --data-dir ./project_release --output-dir ./results --student-id 2022320030
```

All scripts share the data loader, random seed, validation split, evaluation and CSV writer in `utils.py`. BM25 writes to `results/`, weighted TF-IDF to `results/tfidf/`, E5 to `results/dense/` and the combination to `results/hybrid/`. Reuse vectors only for the same release, split, ordering and E5 settings. GPU type and library versions can affect near ties.

### Learning to rank

We trained on an NVIDIA L4 in SageMaker's `conda_pytorch` environment with Python 3.10.20, PyTorch 2.10.0+cu128, NumPy 2.2.6 and the encoder packages above. The two commands below run training and hybrid scoring separately. The first one also generates the fine-tuned dense submission.

```shell
python train.py --data-dir ./project_release --output-dir ./results --student-id 2022320030
python hybrid.py --data-dir ./project_release --output-dir ./results/ltr --student-id 2022320030 --dense-weight 0.75
```

The second command reads the three arrays from `results/ltr/dense/`. We used the CPU environment above for this step. To run both steps together on a single GPU machine with Python 3.10, install the encoder packages above and run the following commands from the repository root.

```shell
python -m pip install scipy==1.15.3 scikit-learn==1.7.2
bash run_ltr.sh ./project_release ./results 2022320030
```

Each epoch saves the current encoder to `results/ltr/checkpoint/`. Training starts from the public E5 weights. The third epoch produces the vectors for both `results/ltr/dense/` and `results/ltr/hybrid/`. Earlier baselines stay in their original folders.

## Experiments

| Method | Local Recall@10 | Local Recall@50 | Kaggle public Recall@10 |
|---|---:|---:|---:|
| BM25 | 20.90% | 37.60% | 0.22701 |
| TF-IDF over all fields | 40.30% | 63.25% | — |
| TF-IDF with a separate title and store score | 44.75% | 67.90% | — |
| TF-IDF with title, store and extra query IDF weight | 45.10% | 67.95% | 0.48051 |
| E5, average of five individual review vectors | 33.85% | 58.05% | — |
| E5, concatenate reviews once | 40.65% | 64.30% | — |
| E5, original and reversed review order | 43.10% | 65.65% | — |
| E5, five cyclic review orders | 43.40% | 65.65% | 0.44949 |
| TF-IDF and E5 with equal weights | 53.75% | 77.15% | 0.56601 |
| E5 fine-tuned with in-batch negatives | 65.25% | 87.30% | — |
| TF-IDF and fine-tuned E5 with equal weights | 61.80% | 83.70% | — |
| 25% TF-IDF and 75% fine-tuned E5 | 66.85% | 86.95% | 0.67620 |

Weighted TF-IDF improved public Kaggle Recall@10 by 25.35 percentage points over BM25. Adding E5 to weighted TF-IDF gained another 8.55 percentage points. All local results use the same 2,000 validation queries and 50,000 candidate products. We used this split to choose the TF-IDF settings, review order and blend weight. A dash means no public score has been recorded.

### How does the encoder learn to rank products?

Following Lecture 10 (slides 21–23) and the P4c exercise, we train on 18,000 review groups and their labeled products. Each product occurs once in this training split. Within a batch, row i of the score matrix compares review group i to every product in the batch. Its correct product is in column i. We divide the cosine scores by 0.02 and use cross-entropy with those column indices as labels. A full batch contains 64 pairs, giving each query 63 in-batch negatives. The last batch has 16 pairs.

We shuffle review order during training and limit each side to 192 tokens. We update the shared encoder with AdamW for three epochs, using a peak learning rate of 0.00001, a 6% linear warmup and linear decay. At inference we restore the 512-token limit, five cyclic orders and all 50,000 candidates. This keeps retrieval settings consistent with the original E5 evaluation.

The mean training loss was 0.3312, 0.1785 and 0.1602 over the three epochs. On the same 2,000 validation groups, the fine-tuned encoder retrieved 1,305 correct products in the top ten, up from 868 for the released E5. It also raised top-50 coverage from 1,313 to 1,746. The two runs used different GPU types.

We repeated the blend experiment after training. With dense weights of 0, 0.25, 0.5, 0.75 and 1, Recall@10 was 45.10%, 54.00%, 61.80%, 66.85% and 65.25%. The 0.75 blend gained 120 hits and lost 88 relative to the fine-tuned encoder alone. We selected it for Recall@10, although the encoder alone found seven more correct products in the top 50. The blend placed 1,879 of the 2,000 correct products in the top 100.

### Do the two signals help each other?

Among the 2,000 validation queries, TF-IDF and E5 both retrieved 598 correct products in the top ten. TF-IDF alone found another 304 and E5 alone found another 270. This motivated combining word matches with semantic similarity.

For each query and each method we subtract the mean score over the catalog and divide by the largest centered score. We then use a weighted average of the two normalized scores for every product. E5 weights of 0, 0.25, 0.5, 0.75 and 1 gave Recall@10 of 45.10%, 50.10%, 53.75%, 51.45% and 43.40%. Equal weighting retrieved 1,075 correct products, 173 more than weighted TF-IDF.

### Why score the title and store separately?

For 1,890 of 2,000 queries, the average token count of BM25's top ten products exceeded the correct product's token count. For the 684 queries whose correct product had fewer than 150 tokens across all fields, BM25 found 44 correct products in the top ten. Weighted TF-IDF found 309. This suggested testing length normalization and giving short identifying fields their own score.

Each product has two vectors, one for all fields and one for title and store. Both use the full catalog's document frequencies. For each term with positive count, we multiply `1 + log(count)` by `log((N + 1) / (df + 0.5))`. We normalize each vector to unit length. The query concatenates the five reviews and raises the IDF factor to `QUERY_IDF_POWER` before normalization. The final score is the full-text cosine similarity plus `TITLE_WEIGHT` times the title and store cosine similarity.

The three TF-IDF rows use `(TITLE_WEIGHT, QUERY_IDF_POWER)` of `(0, 1)`, `(0.6, 1)` and `(0.6, 1.5)` respectively. The last pair is the default. Adding the separate title and store score gained 89 hits. Increasing the query IDF exponent gained 50 hits and lost 43, for a net increase of seven.

### Does review order matter for E5?

The [E5 retrieval format](https://huggingface.co/intfloat/e5-base) uses `query: ` for a query and `passage: ` for the combined title, store, features and description of a product. We cap each input at 512 tokens. This truncates 5,363 products and 629 of the 2,000 validation queries when we concatenate reviews in their original order.

Encoding reviews individually only truncated 148 of the 10,000 reviews. This helped on the 629 long queries (274 hits compared with 258 for concatenation), but hurt on the remaining 1,371 queries (403 hits compared with 555). We kept the reviews together and varied which review came first. Original and reverse order gave 862 hits. Five cyclic orders gave 868. The small difference of six hits on the validation split may not carry over to the test set.

For each group ABCDE, `encode_queries` embeds ABCDE, BCDEA, CDEAB, DEABC and EABCD. Each letter represents a complete review. We take the mean of the final hidden states over non-padding tokens for each sequence and normalize to unit length. Then we average the five sequence vectors and normalize again. The encoder uses a batch size of 64 and BF16 on supported GPUs. Pooling and similarity scores use FP32. We rank all products by the dot product of unit vectors and break ties by ascending product ID.

### BM25 and common validation split

- `build_index` counts words with Python's `Counter` and stores the matching product positions and BM25 scores for each word. `search` adds those scores for the distinct words in five reviews, sorts the products by total score, and returns the requested number of IDs.
- Each catalog document concatenates the title, store, features, and description. The tokenizer decodes HTML entities, strips HTML tags, applies Unicode case folding, and splits on non-alphanumeric characters and underscores. There is no stemming or external stop-word list.
- Each query combines the five review texts. Every distinct query term contributes once. For each matching term, the score is `log(1 + (N - df + 0.5) / (df + 0.5)) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / avg_length))`. Here `tf` is the frequency in the catalog document, `df` is the number of catalog documents containing that term, `k1 = 1.2`, and `b = 0.75`. Equal scores are ordered by ascending product ID.
- The split samples 10% of the sorted distinct labeled product IDs with Python seed 42. All review groups for a product stay in the same partition. The full 50,000-product catalog is searchable for both validation and test queries. BM25 derives vocabulary and term statistics from the catalog. It does not fit on labeled pairs. Keep the training partition for later supervised comparisons.
- Local Recall@10 is the number of validation queries with the correct product in the top 10 divided by all validation queries. Recall@50 measures candidate coverage for later reranking. Test queries have hidden labels and receive an official score through Kaggle.

On the fixed validation split, the baseline retrieved 418 of 2,000 correct products in the top 10 (20.90%) and 752 in the top 50 (37.60%).

## Output files

| File in each method's output folder | Contents |
|---|---|
| `2022320030_final.csv` | Kaggle upload. Matches the column layout and test query order in the official dummy notebook. |
| `split.csv` | One row per labeled query with its product ID and its training or validation assignment. |
| `validation_predictions.csv` | Validation query IDs, gold product IDs, gold rank if it is in the top 50, and the ten predicted IDs. An empty rank means the gold product was outside the first 50. |
| `metrics.json` | Validation counts, scores and retrieval settings. BM25 also logs hashes of the inputs, split and submission. |
| `products.npy`, `validation.npy`, `test.npy` | E5 vectors for later experiments. Products follow ascending item ID order. Queries follow the validation and test CSVs. |

Use a different output directory to compare two runs. Upload only the selected method's `2022320030_final.csv` to Kaggle and set the team name to the assigned User ID from the course roster.
