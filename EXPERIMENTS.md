# DATA304 experiments

See [README.md](README.md) for the submitted model, data and environment. Run the commands below from the repository root.

## Course baselines and reranking

The following results describe intermediate submissions. The [final model](README.md) reached 0.89727 on the public leaderboard.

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

### Cross-encoder reranking

For an end-to-end run, use the learning-to-rank environment above and a new output directory. This command trains E5, generates hybrid candidates, trains the cross-encoder and writes the selected submission to `results_cross/cross/2022320030_final.csv`.

```shell
bash run_rerank.sh ./project_release ./results_cross 2022320030
```

To reuse the fine-tuned E5 checkpoint and vectors already in `results/ltr/`, run these three commands. Keep the same catalog, query order and split. The candidate arrays store positions in the catalog sorted by item ID.

```shell
python candidates.py --data-dir ./project_release --output-dir ./results --student-id 2022320030
python rerank.py --data-dir ./project_release --output-dir ./results --student-id 2022320030
python combine.py --data-dir ./project_release --output-dir ./results --student-id 2022320030
```

The initial [MiniLM cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) uses the pinned revision in `rerank.py`. Its model card and the [Sentence Transformers training description](https://www.sbert.net/docs/pretrained-models/ce-msmarco.html) document MS MARCO passage ranking. Neither lists Amazon product data for fine-tuning. Both retrieval stages run the downloaded models directly. No review text is sent to an external model API.

We mined the candidates on the local Radeon GPU with the saved E5 checkpoint and embeddings, Python 3.12, PyTorch 2.9.1+rocm7.2.1, NumPy 2.2.6, SciPy 1.15.3 and scikit-learn 1.7.2. Cross-encoder training and scoring used the same SageMaker L4 environment as E5 fine-tuning. The full script regenerates the arrays used by `combine.py`.

For a CPU replay using saved scores, keep the official data in `project_release/` and put `candidates.npz`, `validation_logits.npy` and `test_logits.npy` together in `results/cross/`. If you have `cross_scores.zip`, extract it into `results/` to get this layout. Run the last command above. Using the original arrays, we recovered the same 19,858-row CSV (SHA-256 `628bc52009a19371a041b33ca2eb2e4ff552245640570ad5b165b63ff7d1bd1d`). Retraining on different hardware can change close rankings.

### Hard negatives for the E5 query encoder

Run the full pipeline in a fresh directory with the same GPU environment as above.

```shell
bash run_hard.sh ./project_release ./results_hard 2022320030
```

If the fine-tuned E5 checkpoint, product vectors and cross-encoder results are already in `results/`, run just the last stage. It writes to `results/hard/` and leaves the previous submission in `results/cross/`.

```shell
python hard_negative.py --data-dir ./project_release --output-dir ./results --student-id 2022320030
```

### Late interaction

For a clean run with a new output directory, use `bash run_late.sh ./project_release ./results_late 2022320030`. The measured run used the local Radeon GPU. Storing the product token vectors alone takes about 9.2 GiB of GPU memory. To reuse the previous stages with `results/ltr/`, `results/cross/` and `results/hard/` already present, run the following command.

```shell
python late.py --data-dir ./project_release --output-dir ./results --student-id 2022320030
```

The new CSV, validation metrics, token matching scores and model are in `results/late/`. The script keeps the original 100 candidates per query. It computes new product token vectors once per run and reuses them for validation and test.

### Category supervision and a store graph

Use `bash run_aspect.sh ./project_release ./results_aspect 2022320030` to run the full pipeline from the release. The combined submission will be in `results_aspect/late_category/2022320030_final.csv`. If the previous stages are already in `results/`, run just these commands.

```shell
python hard_negative.py --data-dir ./project_release --output-dir ./results --student-id 2022320030 --category
python late.py --data-dir ./project_release --output-dir ./results --student-id 2022320030 --category
```

The first command trains a separate query encoder and writes its vectors and a comparison submission to `results/aspect/`. The second reuses the saved MaxSim scores and writes the selected blend to `results/late_category/`. For the optional store graph comparison run `python relations.py --data-dir ./project_release --output-dir ./results --student-id 2022320030`. It writes validation hit counts to `results/relations/comparison.csv`.

For the learned store models, run `python graph.py --data-dir ./project_release --output-dir ./results --student-id 2022320030` after the category experiment. The script trains three small CPU models and saves their validation predictions and hit counts in `results/graph/`. The measured CPU run used Python 3.14.2, PyTorch 2.15.0 and NumPy 2.4.0 with four PyTorch threads. Keep the encoder packages installed for the shared scoring code. To reproduce both store comparisons from scratch, use `bash run_graph.sh ./project_release ./results_graph 2022320030`.

### Query–product graph

For a full run with the GPU environment described above, use a fresh output directory. The store models are independent comparisons and are skipped here.

```shell
bash run_bipartite.sh ./project_release ./results_bipartite 2022320030
```

The original submission is in `results_bipartite/late_category/` and the new candidate is in `results_bipartite/bipartite/`. For the measured run we reused the category experiment's arrays in `results/` and executed only the last step on the CPU.

```shell
python bipartite.py --data-dir ./project_release --output-dir ./results --student-id 2022320030
```

The resulting `results/bipartite/2022320030_final.csv` has SHA-256 `57a1128d682f8ca70b1d17502057caa9ab2a0457f83baf30e660d0d186b3f5db` with the saved arrays.

### Selecting evidence for the top 20

To train from the release, use the GPU environment above and a new output folder. The graph and evidence predictions are saved separately in `bipartite/` and `evidence/`.

```shell
bash run_evidence.sh ./project_release ./results_evidence 2022320030
```

To reuse the category and MaxSim pipeline, run only the last stage. This stage needs the original LTR and MiniLM checkpoints, the candidate arrays and the saved scores and vectors used by `bipartite.py`.

```shell
python evidence.py --data-dir ./project_release --output-dir ./results --student-id 2022320030
```

The measured run used the saved arrays, the local Radeon GPU with PyTorch 2.9.1+rocm7.2.1 and Transformers 4.49.0 for encoding and training, and NumPy 2.4.0 for the final ranking. The CSV in `results/evidence/` has SHA-256 `ad44d5404476ae8b634b52b85e8af94ee08819b8a213638ff7e97fc92da94bd0`. Retraining can change near ties.

### Wider retrieval and BGE inputs

With the existing `ltr`, `hard` and `aspect` checkpoints, the original product vectors and the corresponding validation and test vectors, run the following command from the repository root. It builds candidates and model inputs, checks two forward passes and stops. It uses the same encoder packages as the dense runs.

```shell
bash run_wide.sh ./project_release ./results 2022320030
```

For a fresh directory, add `--from-release` as the fourth argument. This **retrains the earlier models** before preparing the BGE inputs. Use a new directory to preserve existing checkpoints. The measured run reused the earlier checkpoints. We encoded the training queries on the local Radeon GPU and computed candidate scores with NumPy 2.4.0 on the CPU.

We chose [BAAI/bge-reranker-large](https://huggingface.co/BAAI/bge-reranker-large/tree/55611d7bca2a7133960a6d3b71e083071bbfc312) as a larger cross-encoder. The [training data card](https://huggingface.co/datasets/Shitao/bge-reranker-data) covers both large and base. The [authors’ dataset list](https://github.com/FlagOpen/FlagEmbedding/blob/master/research/reranker/README.md#fine-tune) includes MS MARCO, Natural Questions, HotpotQA, NLI and multilingual sources. It lists no Amazon product fine-tuning dataset. We downloaded the released weights and tokenizer only. The project inputs all come from the course release.

`wide.py` writes the candidates, scores, split and coverage counts in `results/wide/`. `bge_data.py` prepares the training groups and token IDs. Treat the token files as private course data. To run on another machine, copy `bge.py`, `combine.py`, `utils.py` and the following files under `results/wide/` with their relative paths intact.

- Training uses `products.npz`, `train_tokens.npz` and `pairs.npy`.
- Validation adds `ids.json`, `validation_tokens.npz` and `validation.npz`.

The default `python bge.py` only checks the inputs. Training needs a new model directory. We used SageMaker's NVIDIA L4 with Python 3.10.20, PyTorch 2.10.0+cu128 and Transformers 4.49.0. Use `--negatives 15` for the comparison model initialized from the same released weights.

```shell
python bge.py --stage train --negatives 7
python bge.py --stage validate --negatives 7 --top-k 150
python bge.py --stage validate --negatives 7 --top-k 300
```

The first validation run scores prefixes of 50, 100 and 150. The next run reuses those logits and scores ranks 151–300. The model and results are saved separately in `results/bge7/` or `results/bge15/`.

Use the following commands to compare rank fusion on the validation split. They need the earlier evidence run, both wide candidate files, and the corresponding BGE validation logits. Each output folder contains a comparison table and query-level validation predictions.

```shell
python bge_fusion.py --output-dir ./results --models 7
python bge_fusion.py --output-dir ./results --models 15
python bge_fusion.py --output-dir ./results --models 7 15
```

To reproduce the entire validation experiment from the course release, use `bash run_bge.sh ./project_release ./results_bge 2022320030` in a fresh output directory. This trains the earlier models and both BGE models. The rank fusion step evaluates validation only.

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
| Fine-tuned cross-encoder alone on the hybrid top 100 | 49.25% | 81.30% | — |
| Equal blend of hybrid and fine-tuned cross-encoder | 69.25% | 89.20% | — |
| 30% TF-IDF, 45% fine-tuned E5, 25% fine-tuned cross-encoder | 70.05% | 89.20% | 0.70762 |
| E5 query encoder after one additional epoch with hard negatives | 65.00% | 84.50% | — |
| Hybrid with the updated query encoder | 69.90% | 87.70% | — |
| Cross-encoder blend with both E5 query encoders | 70.50% | 89.70% | 0.71366 |
| MaxSim on the existing E5 checkpoint within the top 100 | 60.15% | 85.00% | — |
| MaxSim after token-level ranking training within the top 100 | 62.00% | 86.90% | — |
| 85% previous blend and 15% trained MaxSim | 71.25% | 89.50% | — |
| E5 with category supervision, dense retrieval alone | 68.30% | 87.30% | — |
| Category supervision replacing the hard-negative encoder at its original weight | 70.25% | 89.80% | — |
| Trained MaxSim with the category encoder at its selected weight | 71.65% | 89.80% | 0.72454 |
| Category and MaxSim blend with 5% independent MLP | 71.55% | 89.75% | — |
| Category and MaxSim blend with 5% store GCN | 71.65% | 89.75% | — |
| Category and MaxSim blend with 5% store attention | 71.30% | 89.80% | — |
| Query–product graph using the unlabeled test queries as a reference | 73.60% | 90.40% | 0.74297 |
| Top 20 with field matching and selected passages | 74.25% | 90.40% | 0.74710 |
| Four retrieval scores within the new top 300 | 69.75% | 88.30% | — |
| Retrieval and BGE with 15 negatives, equal weights on 300 products | 73.65% | 90.90% | — |
| Evidence ranking fused with the graph and BGE with 15 negatives | **75.75%** | 91.70% | — |

Weighted TF-IDF improved public Kaggle Recall@10 by 25.35 percentage points over BM25. Adding E5 to weighted TF-IDF gained another 8.55 percentage points. All local results use the same 2,000 validation queries and 50,000 candidate products. We used this split to choose the TF-IDF settings, review order and blend weight. A dash means no public score has been recorded.

### How does the encoder learn to rank products?

Following Lecture 10 (slides 21–23) and the P4c exercise, we train on 18,000 review groups and their labeled products. Each product occurs once in this training split. Within a batch, row i of the score matrix compares review group i to every product in the batch. Its correct product is in column i. We divide the cosine scores by 0.02 and use cross-entropy with those column indices as labels. A full batch contains 64 pairs, giving each query 63 in-batch negatives. The last batch has 16 pairs.

We shuffle review order during training and limit each side to 192 tokens. We update the shared encoder with AdamW for three epochs, using a peak learning rate of 0.00001, a 6% linear warmup and linear decay. At inference we restore the 512-token limit, five cyclic orders and all 50,000 candidates. This keeps retrieval settings consistent with the original E5 evaluation.

The mean training loss was 0.3312, 0.1785 and 0.1602 over the three epochs. On the same 2,000 validation groups, the fine-tuned encoder retrieved 1,305 correct products in the top ten, up from 868 for the released E5. It also raised top-50 coverage from 1,313 to 1,746. The two runs used different GPU types.

We repeated the blend experiment after training. With dense weights of 0, 0.25, 0.5, 0.75 and 1, Recall@10 was 45.10%, 54.00%, 61.80%, 66.85% and 65.25%. The 0.75 blend gained 120 hits and lost 88 relative to the fine-tuned encoder alone. We selected it for Recall@10, although the encoder alone found seven more correct products in the top 50. The blend placed 1,879 of the 2,000 correct products in the top 100.

### Can a cross-encoder distinguish similar products?

The fine-tuned hybrid retrieved 1,337 correct products in the top ten. Another 542 appeared at ranks 11 through 100. We followed Lecture 11, slides 11–15, and scored each of the first 100 products jointly with the reviews. The remaining 121 correct products were outside that candidate set. This limits validation Recall@10 to 93.95% even with perfect reranking.

For each training group we scored the catalog with the 75% fine-tuned E5 blend, using the original review order for the query vector to reduce computation. We removed its labeled product and kept the 20 highest-scoring wrong products. Each training group compares its correct product with the first wrong product and two others sampled from the remaining 19. The cross-entropy loss over the four logits rewards a high score for the correct product. Training uses 16 groups per batch, AdamW, a peak learning rate of 0.00002, 6% linear warmup and linear decay over two epochs.

The model reads the first 48 tokens from each review, followed by up to 141 product tokens. Three special tokens bring the maximum length to 384. This gives all five reviews space, but can discard specific details later in a review or product description. The mean loss fell from 1.2505 to 1.1132. Validation and test both use the original five-order hybrid candidates.

For each query we rescale each method's scores within the 100 candidates by subtracting the minimum and dividing by the range. A 50/50 blend of the rescaled hybrid score and cross-encoder logit reached 69.25% Recall@10. Reducing the cross-encoder share to 35% reached 69.90%. We then let the lexical and dense weights vary separately. The best three-way blend used 30% TF-IDF, 45% E5 and 25% cross-encoder. It found 1,401 products, only three more than the two-way blend at 35%. These are comparisons on the same split used for model selection.

| Score used within the same 100 candidates | Recall@10 | Recall@50 |
|---|---:|---:|
| 40% TF-IDF and 60% E5, rescaled within the shortlist | 66.60% | 87.00% |
| 30% TF-IDF, 45% E5, 25% released cross-encoder | 65.50% | 86.65% |
| 30% TF-IDF, 45% E5, 25% fine-tuned cross-encoder | 70.05% | 89.20% |

The released cross-encoder ran on the Radeon GPU. We repeated validation with the fine-tuned checkpoint on that GPU to check the comparison. It also retrieved 1,401 correct products at ten and retrieved 1,783 at fifty, one fewer than the L4. The weights stayed fixed throughout this check. Increasing the inference limits from 48 to 64 tokens per review and from 141 to 189 product tokens reduced the top-ten count to 1,394. Reading the end of each review instead of the start gave 1,390. Averaging the two sets of logits gave 1,401 at twice the scoring cost. We kept the original limits and a single pass.

Relative to the first-stage hybrid, the final blend recovered 101 products and lost 37. Of the recovered products, 71 started at ranks 11–20, 28 at ranks 21–50 and two at ranks 51–100. Among the 411 queries whose correct product fit within 141 tokens, hits rose from 268 to 285. For the other 1,589 queries, hits rose from 1,069 to 1,116. The gain was larger in percentage points for short product descriptions. Length may correlate with other differences between products, so this result alone cannot establish the effect of truncation.

### Does training on confusing products help retrieval?

Lecture 10, slide 23 describes using other positives in the batch as negatives. We added the top 20 incorrect hybrid results for each training query. The product embeddings stayed fixed. Starting from the trained E5 checkpoint, we updated the query encoder for one epoch on the Radeon GPU with batches of 32, shuffled reviews, a 256-token limit and a temperature of 0.02. AdamW used a peak learning rate of 0.000005, 6% linear warmup and linear decay. The batch size and input length also changed, so this comparison cannot isolate the effect of negative selection.

Dense top-ten hits fell from 1,305 to 1,300. With 25% TF-IDF and 75% dense scores, hits rose from 1,337 to 1,398, but top-100 coverage rose by only one product, from 1,879 to 1,880. We therefore reused the original 100 candidates and cross-encoder scores to compare the two query encoders within the same shortlist.

We scaled each encoder's scores separately to [0, 1]. Within the 45% dense component, updated encoder shares of 0%, 25%, 50%, 75% and 100% gave 1,401, 1,410, 1,409, 1,401 and 1,393 top-ten hits. The 25% share recovered 27 products and lost 18. Public Kaggle Recall@10 increased from 0.70762 to 0.71366.

### Can token matches recover details lost in a single vector?

Following Lecture 11, slides 16–25, we encoded the reviews and products separately and retained one unit vector per token. For each review token we found its largest dot product with a product token, then summed these maxima (MaxSim). We used up to 40 tokens from each of the five reviews and 128 positions per product. Prefixes, special tokens and padding were excluded from the score.

We started from the shared E5 checkpoint trained with in-batch negatives. One more epoch used batches of 16 pairs, with one additional hard negative for each query sampled from its top 20 errors. For the training loss we divided MaxSim by the number of review tokens, then applied cross-entropy with temperature 0.02. We used AdamW with a peak learning rate of 0.00001, 6% warmup and linear decay. Standalone top-ten hits within the same shortlist rose from 1,203 to 1,240.

We scaled the new MaxSim scores to [0, 1] within each shortlist. Weights of 0%, 5%, 10%, 15%, 20%, 25%, 30%, 40%, 50%, 75% and 100% gave 1,410, 1,422, 1,424, 1,425, 1,422, 1,421, 1,424, 1,404, 1,384, 1,333 and 1,240 top-ten hits. At 15%, 33 correct products entered the top ten and 18 left. Hits at 50 fell by four. The choice of 15% reflects the course metric, with only a one-hit advantage over 10% and 30% on the tuning split.

### Can category supervision improve product matching?

Lecture 11, slides 26–38, motivated a second training objective. We summed the fixed product embeddings for each of the 500 category paths in the 18,000 training pairs and normalized each sum to unit length. These vectors served as a fixed classifier. We added half the category cross-entropy to the original hard-negative ranking loss, using temperature 0.02 for both objectives. Category labels for held-out reviews were used only to measure classification accuracy. At test time the encoder needs only the five reviews.

| Query encoder | Correct category out of 2,000 | Dense hits at 10 | Dense hits at 50 |
|---|---:|---:|---:|
| Original in-batch training | 1,428 | 1,305 | 1,746 |
| Additional ranking loss with hard negatives | 800 | 1,300 | 1,690 |
| Same additional training with category loss | 1,422 | 1,366 | 1,746 |

Changing only the query model in the MaxSim blend increased top-ten hits from 1,425 to 1,426 at the original 25% share of the dense component. We then varied the category encoder's share of that component. At 0%, 25%, 50%, 75% and 100%, hits were 1,418, 1,426, 1,427, 1,433 and 1,424. At 75%, we gained 33 and lost 25 relative to the preceding MaxSim blend. The selected formula is 15% MaxSim plus 85% of a mixture of 30% TF-IDF, 45% dense scores and 25% cross-encoder. Within that 45%, original E5 contributes 25% and category-supervised E5 contributes 75%. The eight-hit gain includes weight selection on the same validation split.

The combined submission scored 0.72454 on the public leaderboard, up from 0.71366 for the hard-negative blend. This comparison includes MaxSim, category training and the weight change. The uploaded CSV has SHA-256 `25e9fbbc6ca72ef29206b9bca0c821c47399822c868e9fba89d5c76e8e0dfcf5`.

### Does a shared store help identify the right product?

As a first test of the relation methods in Lectures 12–15, we linked each product to its listed store after trimming whitespace and folding case. Of the 50,000 products, 33,418 shared a store with at least one other product. We compared a two-step random walk from product to store to product (the store mean) with a similarity-weighted mean over the other products in the store. The second variant used a softmax over cosine similarities with temperature 0.05. Both used fixed embeddings and kept the product's own vector for missing or singleton stores.

We mixed each product vector with its neighbor mean, renormalized it and measured the change in query similarity on the same 100 candidates. We applied only that change, scaled by the dense component's weight, to the previous ranking. At neighbor shares of 0%, 10%, 25%, 50% and 100%, the store mean gave 1,433, 1,433, 1,407, 1,374 and 1,290 hits. The weighted mean gave 1,433, 1,434, 1,418, 1,366 and 1,262. The best variant gained 22 hits but lost 21. We kept the simpler category blend.

### Can a learned layer use store information more effectively?

We built one graph per query. Each candidate is a node. Candidates from the same nonempty store are neighbors, and each candidate also sees itself. We compared an independent MLP, a mean aggregation layer (Lecture 13, slides 32–39) and a layer with learned dot-product attention (Lecture 14, slides 13–17). All three preserve the original hidden vector through a residual connection.

Each product has 25 query-dependent features. We compare the five reviews to the title, store, features, description and within-field word pairs. For each group we measure log vocabulary size, match count, summed IDF, highest IDF and extra IDF from matches across distinct reviews. We apply log1p and standardize using training statistics. For each of the 18,000 training queries the correct item competes with its 20 hard negatives. Training uses cross-entropy, 32 hidden units, AdamW at 0.003, batches of 128 and six epochs. Candidate position and product ID are excluded from the features.

| Top-ten hits out of 2,000 | Alone | 5% of total score | Replace five percentage points of TF-IDF |
|---|---:|---:|---:|
| Independent MLP | 1,025 | 1,431 | 1,425 |
| GCN | 1,028 | 1,433 | 1,427 |
| Graph attention | 1,016 | 1,426 | 1,430 |

All variants rerank the same 100 candidates. Only 805 of the 1,879 retrieved correct products had another candidate from the same named store. The 5% GCN blend gained 14 hits and lost 14. A store can identify a family of products while leaving several similar variants hard to distinguish. The change from 21 nodes in training to 100 at evaluation also changes the neighborhood sizes. We retained the previous ranking for the next experiment.

### Does a product match this query more closely than other queries?

Lecture 15 (slides 9–11) connects two kinds of nodes in a pin–board graph. We adapted that idea by connecting each review group to its 100 candidate products. A high score can be less distinctive if the same product also scores well for many other groups. We used a weighted degree correction to measure this effect. It has no additional trainable parameters.

For a query `q` and product `p`, let `s(q,p)` be the category and MaxSim blend. The edge weight is `exp((s(q,p) - 1) / T)`. Sum the incident weights to get the product degree `D(p)`. Normalizing the edge by this degree gives the reverse probability of a query given a product. Combining the original score with the reverse log probability on the same scale gives `s(q,p) - a * T * log(D(p))`, up to a constant shared by all candidates. We used `T = 0.15` and `a = 0.5`. A product can still appear in many predictions.

The project permits using the provided test reviews (page 5). The test graph uses only the 19,858 unlabeled test queries and their scores. Each validation query is added independently to that fixed graph. We include its own edge weight once, just as for a test query. Validation labels are used only for evaluation. This is a transductive experiment, so the query pool matters.

| Reference at validation time | Hits at 10 | Hits at 50 |
|---|---:|---:|
| Original ranking | 1,433 | 1,796 |
| 2,000 validation queries only | 1,451 | 1,797 |
| All validation and test queries together | 1,470 | 1,807 |
| Test queries plus the current validation query | 1,472 | 1,808 |

With the last reference, reverse weights of 0, 0.25, 0.5, 0.75 and 1 gave 1,433, 1,460, 1,472, 1,456 and 1,421 top-ten hits. At weight 0.5, temperatures of 0.10, 0.15, 0.20 and 0.30 gave 1,464, 1,472, 1,466 and 1,444 hits. We selected the settings on this same validation split.

The selected ranking recovered 67 correct products and lost 28. The median weighted degree of the correct product was 0.57 for the gains and 2.34 for the losses. This suggests that the correction can also suppress a genuinely relevant product when it matches many queries. All 121 products missed by the original top 100 remain out of reach. Public Kaggle Recall@10 rose from 0.72454 to 0.74297, a gain of 1.843 percentage points.

### Does choosing what to read help at a fixed input length?

Lecture 16 discusses compact representations and selecting evidence for a query (PDF pages 28–39 and 43–49). We adapted these ideas using our local E5 and MiniLM checkpoints. We made no external LLM calls. The original MiniLM limits cut off 6,060 of the 10,000 validation reviews and 40,092 of the 50,000 catalog entries.

1. **Field matching.** We encoded three fields per product with the original fine-tuned E5 model. The fields were title with store, features, and description. For each candidate we kept the highest cosine similarity across available fields, once with the whole review group and once per review. We added the group score and the mean of the five individual scores, then scaled the result to [0, 1] within the 100 candidates.
2. **Passage selection.** We scored tokens shared by the review group and the candidate with squared catalog IDF. We selected the highest-scoring contiguous window of up to 48 tokens in each review. On the product side we retained the first 48 tokens and selected up to 93 more from the remaining text. This changed the input for 38,170 of 40,000 validation pairs while keeping each pair's token count fixed.
3. **Additional training.** We continued from the MiniLM checkpoint for one epoch on the 18,000 training queries. Each query had one positive and three randomly sampled errors from the original 20 hard negatives. We used cross-entropy, AdamW, batches of 16, a peak learning rate of 0.00001 and 6% warmup. Mean loss was 0.9976.

The original graph ranking placed 1,621 correct items in its top 20. MiniLM alone within those same 20 candidates found 1,168 at rank 10 or better using prefixes, 1,255 using selected passages, and 1,295 after the additional training. All three counts use the full 2,000-query denominator.

For the final blend we fixed the graph penalty and reranked only the top 20. Let `G` be the graph score, `B` its pre-correction blend, `F` the field score and `R` the range of the original MiniLM logits across the 100 candidates. The new score is `G + 0.10 * (F - B) + 0.50 * 0.85 * 0.25 * (new_logit - old_logit) / R`. The last two fixed factors reflect MiniLM's share of the original blend.

| Change to graph ranking | Hits at 10 | Recall@10 |
|---|---:|---:|
| None | 1,472 | 73.60% |
| Field matching only | 1,474 | 73.70% |
| Selected passages without extra training | 1,468 | 73.40% |
| Selected passages with extra training | 1,474 | 73.70% |
| Field matching and trained passage model | 1,485 | 74.25% |

With the passage share fixed at 0.50, field weights of 0, 0.05, 0.10, 0.15 and 0.20 gave 1,474, 1,479, 1,485, 1,476 and 1,480 hits. With the field weight fixed at 0.10, passage shares of 0, 0.25, 0.50, 0.75 and 1 gave 1,474, 1,477, 1,485, 1,478 and 1,475. The chosen combination gained 42 hits and lost 29. This small net gain comes from the split used for tuning. Recall@50 cannot change when only the first 20 items move.

Public Kaggle Recall@10 increased from 0.74297 to 0.74710 (+0.413 percentage points). The final stage could not promote the 258 validation targets ranked 21–100 by the graph. Another 121 were already missing from the first 100 candidates.

### How many correct products survive a wider first stage?

The previous top 100 missed 121 targets, so even a perfect reranker on that list would reach at most 93.95% validation Recall@10. We retrieved 300 products per query using 25% TF-IDF and 75% category E5. We then sorted those same products by the mean of TF-IDF, the original fine-tuned E5, category E5 and hard-negative E5. Each signal uses the same full-catalog normalization as the hybrid method. The first 150 are a prefix of the 300.

| Validation ordering | Hits at 100 | Hits at 150 | Hits at 300 |
|---|---:|---:|---:|
| Original fine-tuned E5 and TF-IDF | 1,879 | 1,913 | 1,964 |
| Category E5 and TF-IDF | 1,892 | 1,924 | 1,971 |
| Four scores inside the category pool | 1,894 | 1,925 | 1,971 |

At 150 the new list retained all 1,879 original hits and added 46. Extending the original ranking to 150 added 34. The two sets of additional hits shared 26 targets. At the same cutoff of 150 the new list gained 20 and lost eight, a net gain of 12 over the original ranking. It gained just one hit overall compared with the category ranking at 150.

Expanding the new list to 300 recovers another 46 at twice the pair count. For 1,900 top-ten hits, the reranker can afford to miss only 25 of the retrieved targets at 150, or 71 at 300. These are coverage limits. Before reranking, the four-score method achieved 69.75% Recall@10 and 88.30% Recall@50.

For the next comparison, we mined 300 wrong products for each of the 18,000 training groups, removing only that group's known positive. We used one review order for mining and the saved five-order query vectors for validation and test. We kept the highest-ranked error and sampled three errors at ranks 2–20, two at 21–100 and one at 101–300. The 15-negative version adds four, two and two from those bands. Both versions place the correct product first. Each input uses up to 48 tokens per review, 136 product tokens and eight special tokens, at most 384 in total.

We trained for one epoch using cross-entropy over each group, frozen input embeddings, AdamW at 0.00001, 6% warmup and eight queries per update. We compared BGE alone and a 50% blend with retrieval after rescaling each score to [0, 1] within each candidate set. This comparison precedes any graph correction.

### Does doubling the number of scored pairs help?

Both runs started from the same released weights and made 2,250 updates on the same 18,000 queries in the same order. With seven negatives the model scored 144,000 pairs in training. With fifteen it scored 288,000. The final batch finished after 4,946 and 9,468 seconds respectively on the L4. Both models saw each training query once, so the experiment leaves the effect of a second epoch open.

| Candidates | BGE, 7 negatives | BGE, 15 negatives | 50% blend, 7 negatives | 50% blend, 15 negatives |
|---:|---:|---:|---:|---:|
| 50 | 1,337 (66.85%) | 1,339 (66.95%) | 1,463 (73.15%) | 1,458 (72.90%) |
| 100 | 1,301 (65.05%) | 1,315 (65.75%) | 1,467 (73.35%) | 1,471 (73.55%) |
| 150 | 1,282 (64.10%) | 1,301 (65.05%) | 1,468 (73.40%) | 1,472 (73.60%) |
| 300 | 1,268 (63.40%) | 1,278 (63.90%) | 1,470 (73.50%) | 1,473 (73.65%) |

Each cell reports hits at ten and Recall@10 on all 2,000 validation queries. At 150 candidates the additional negatives helped BGE alone on 86 queries and hurt it on 67. After blending, the gains and losses narrowed to 33 and 29. The net gain was four hits, or 0.20 percentage points.

### Do BGE and the earlier evidence model recover different products?

With seven negatives, the 150-candidate blend found 60 targets that the earlier evidence model missed and lost 77 that it had found. We therefore tested whether combining the two rankings could retain more of the gains. We kept the original evidence ranking of 100 products and built a separate BGE ranking. Reciprocal rank fusion adds `1 / (c + rank)` for each list that contains a product. Ranks start at one. We first compared constants of 10 and 60, then tested 1 to give more weight to the highest ranks. Ties follow the earlier list, then the new list.

For the new list we also tested the query–product graph correction. We recomputed the degrees for each candidate count using the four retrieval signals on the unlabeled test queries and the current validation query's own edge. This avoids scoring the full test set with BGE during model selection. Applying the penalty before averaging retrieval with BGE halves its contribution. Applying it after averaging uses the entire penalty. The original evidence graph stayed fixed because its candidates never changed.

We compared four candidate counts, three graph settings and three fusion constants for each of the following BGE choices. For the two-model comparison we rescaled each model's scores separately and took their mean. Below is the best validation Recall@10 for each choice. All three used 300 candidates and applied the graph penalty after blending.

| BGE training negatives | Fusion constant | Hits at 10 | Recall@10 | Recall@50 | Gains / losses vs. evidence |
|---|---:|---:|---:|---:|---:|
| 7 | 60 | 1,508 | 75.40% | 90.75% | 47 / 24 |
| 15 | 1 | 1,515 | 75.75% | 91.70% | 53 / 23 |
| Mean of both | 60 | 1,513 | 75.65% | 91.05% | 50 / 22 |

Holding the constant at 1 with the same graph and 300 candidates gave 1,502, 1,515 and 1,508 hits respectively. For the 15-negative model at this setting, scoring 50, 100, 150 and 300 candidates gave 1,488, 1,501, 1,507 and 1,515 hits. Going from 150 to 300 added 300,000 pairs and took another 2,219 seconds on the L4 for eight additional hits. We used the same 2,000 queries to select and evaluate settings. Small differences may change on held-out data. These experiments have no Kaggle score yet.

### Why did the larger reranker yield a smaller gain in the complete system?

The two top-100 lists shared 87.2 candidates per query on average. On these identical subsets, the earlier MiniLM ranked 994 targets in the first ten. BGE ranked 1,311 there with seven negatives and 1,322 with fifteen. All counts use the full 2,000 queries. The correct product was in 1,868 intersections. The models also differ in training groups, input formatting and optimization, so this comparison cannot isolate the effect of model size.

The wider pool recovered 92 targets missing from the original top 100. With seven negatives, BGE alone ranked 13 of these in the top ten. The 50% retrieval blend ranked one there, and applying the graph correction to the blend raised that count to six. At `c = 60`, the tenth fused score exceeded `1 / 61` on every query. A product appearing in only one list could never reach that threshold, even at rank one. All 47 gains over the evidence model came from reordering products already in the original 100, while 24 previous hits were lost.

With the same 300 candidates and graph settings, reducing `c` to 1 recovered three of the 92. Total hits fell from 1,508 to 1,502. The ability to promote new products came at the cost of displacing other correct products. These settings were explored on the same split.

The best 15-negative run recovered two of those 92 in its final ten. BGE alone found eleven, the equal blend found one and the graph-corrected blend found eight. Combining rankings kept 51 of the 53 gains within the original 100. This suggests that the fusion rule can suppress strong matches found by only one model.

The original 1,515-hit BGE ranking missed 485 targets. Of these, 319 ranked 11–50, 137 were retrieved in the 300 but fell outside the final 50, and 29 were missing from the candidate pool. Even perfect ordering of the final 50 could reach only 1,834 hits (91.70%). Reaching 1,900 would require at least 66 additional hits from outside those 50. The final test ranking is still unmeasured for this configuration.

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
| `cross/candidates.npz` | Training negatives, the 100 candidate positions per validation or test query and their two retrieval scores. |
| `cross/validation_logits.npy`, `cross/test_logits.npy` | Fine-tuned cross-encoder scores in the original candidate order. |
| `cross/training.json`, `cross/checkpoint/` | Training settings, losses and the trained model. |

Use a different output directory to compare two runs. Upload only the selected method's `2022320030_final.csv` to Kaggle and set the team name to the assigned User ID from the course roster.


## Review matching experiments

The submitted pipeline uses the steps below. The first two lists are merged by product ID. All subsequent comparisons operate on the merged candidates.


1. `joint.py` starts from the E5 learning-to-rank checkpoint. Three reviews and two reviews from the same product form separate views. The model learns both directions of review-to-product retrieval and a contrastive loss between the two views. We mix the similarities from two epochs.
2. `profile_features.py` predicts ten statistics from the metadata, including the review date range and vote counts. Five product folds keep a product's reviews out of its initial estimate. `robust_profile.py` accounts for seller effects and uses a multivariate Student distribution to reduce sensitivity to outliers.
3. `review_pairs.py` compares new review groups against available training reviews. `pair_score.py` uses strong retrieval matches as noisy positive pairs. `stream.py` makes additional splits of the ten reviews in each plausible pair. It measures how their dates, votes and purchase flags agree. Each test query is scored by a model trained without its own pseudo-label. Validation labels are used only for evaluation.
4. `pair_fusion.py` aligns the two candidate lists by product ID. `joint_fusion.py` combines reciprocal ranks, BGE logit gaps, joint cosine scores, metadata likelihoods and review links. The independent version scores each query separately. The soft version reduces the weight of a product when other queries have strong evidence for it. A product can still appear in several lists. The category prior and occupancy assumptions are hypotheses. The course data specification does not guarantee an exact amount of product overlap.

The official project description on page 5 allows using unlabeled test reviews for training. Tutorial 3-1 on page 7 describes pseudo-labeling. Review text stays on the local or course machine. The methods use no external inference API. The soft matching updates are based on [Williams and Lau](https://arxiv.org/abs/1209.6299) and the partial matching interpretation in [Sadinle](https://arxiv.org/abs/1601.06630). The popularity correction is related to [querybank normalization](https://arxiv.org/abs/2112.12777).

| Stage | Purpose |
|---|---|
| `large` | Train [E5-large](https://huggingface.co/intfloat/e5-large/tree/4dc6d853a804b9c8886ede6dda8a073b7dc08a81) with [gradient caching](https://arxiv.org/abs/2101.06983) and category-based batches. The [E5 paper](https://arxiv.org/abs/2212.03533) documents NLI, MS MARCO and Natural Questions fine-tuning. |
| `attributes` | Compare measurement, color, material, number and seller matches with and without title terms and two-word phrases. |
| `balance` | Compare the observed difference between review groups to the expected difference under a random split. Fit the coefficients on unlabeled test pairs. |
| `distribution` | Compare 30 features of training matches to the expected features of test pairs. The target gives each category the same weight. |

## Larger candidate pool (validation only)

The optional experiment used [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base/blob/ea980cb0a6c2ae4b936e82123acc929f1cec04c1/README.md). Its card describes pretraining only. This experiment is separate from the submitted model.

For a full run starting from the release, use fresh directories and the public model's 4.49.0 environment. Install the Qwen dependency in a separate directory.

```bash
python -m pip install --no-deps --target ./qwen_packages transformers==4.53.3
bash run_expanded.sh ./project_release ./baseline ./experiment ./qwen_packages
```


Each row has two previous lists of 100 and 220 products from a new full-catalog search. There are 420 slots before duplicates are removed. Compare products on E5-large and Qwen similarity, density, estimated review statistics, estimated vocabulary and category agreement. Align new and old scores by the median difference on shared candidates. The earlier text score contributes 65% where available. Apply the existing comparison to training reviews separately, then adjust the rankings for competition between queries. Output files go in `experiment/expanded_rank`.

The validation result was 1,716/2,000 at ten and 1,932 at fifty. Relative to the initial 1,515-hit system, 226 queries improved and 25 regressed at ten. Relative to the model submitted on December 16, 39 improved and 31 regressed. For the latter difference, a paired bootstrap resampling categories 5,000 times (seed 42) gave an interval from −0.39 to +1.19 percentage points. Reusing this validation split for model selection creates additional uncertainty.
