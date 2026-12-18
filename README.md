# DATA304 · Identifying products from five buyer reviews

The submitted model scored **0.89727 public Recall@10** on Kaggle. It found **1,708/2,000** validation products in the top 10 and **1,900/2,000** in the top 50. The public leaderboard and the product-disjoint validation split cover different queries.

## Data

Run commands from the repository root in Bash. Extract the [official course archive](https://drive.google.com/file/d/1vtGQnMpvHH_mGBs_fZvIOKK5yrLA5K0Q/view?usp=sharing) so that `project_release/` directly contains `catalog.json`, `train_gold.json`, `test_queries.json` and `category_taxonomy.txt`. Keep the original files and row order. Use separate environments for CPU replay and GPU training.

## Reproduce the submitted CSV on CPU

Download [scores-089727.zip](https://github.com/MSH03/20262R0136DATA30400/releases/download/v1.0.0/scores-089727.zip) into the repository root. While the repository is private, sign in with an account that has access. The archive contains numeric model outputs and candidate row indices for both splits. The code computes the final scores and cross-query adjustment, ranks candidates and maps them to IDs from the course data.

Tested with Python 3.14.2, NumPy 2.4.0 and PyTorch 2.15.0+cpu on Windows. On Linux with Python 3.10.20, NumPy 2.2.6 and PyTorch 2.10.0+cu128, the same ranking runs on CPU. Skip the install line when using that Linux environment.

```bash
python -m pip install numpy==2.4.0 torch==2.15.0 --extra-index-url https://download.pytorch.org/whl/cpu
bash run_replay.sh ./project_release ./scores-089727.zip ./replay
```

The script verifies the archive, extracts it under the output folder and checks both CSVs against the submitted run. Use a new output folder each time. The Kaggle file is `replay/2022320030_final.csv` (19,858 queries, ten distinct products per query). Its SHA-256 is `778184e0be544df3cc49c46d1b6097f6c6daa7968a6e46f9fcd913c479ab3612`.

## Train and predict from the original data

Use an NVIDIA GPU with BF16 support. For a single-machine run, use the SageMaker L4 environment with 24 GB VRAM, Python 3.10.20 and PyTorch 2.10.0+cu128. The submitted run also used a local Radeon GPU with PyTorch 2.9.1+rocm7.2.1 for the initial E5 and joint embeddings (Transformers 4.44.2 for the joint encoder). Keep the existing CUDA build if installed. The model downloads require internet access. This path builds the intermediate files locally and does not use the score archive.

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-research.txt
bash run_best.sh ./project_release ./baseline ./experiment
```

Use fresh directories for `baseline` and `experiment`. The submitted variant is:

```text
experiment/fusion_100/calibrated/uniform/rank_balance/gap_3/category/large/soft/2022320030_final.csv
```

Python, NumPy, PyTorch and CUDA use seed 42. Retraining can change close rankings across hardware and library versions. Exact file hashes apply to the frozen scores. To extract a new score archive's inputs and rerun the ranking after training, use a fresh `features` directory.

```bash
python score_bank.py --baseline ./baseline --experiment ./experiment --scores ./features --data-dir ./project_release --output-dir ./from_training --student-id 2022320030
```

## Methods and results

| Method | Validation R@10 | Validation R@50 | Kaggle public R@10 |
|---|---:|---:|---:|
| [BM25](EXPERIMENTS.md#bm25-and-tf-idf) | 0.2090 | 0.3760 | 0.22701 |
| [Dense E5-base](EXPERIMENTS.md#dense-retrieval) | 0.4340 | 0.6565 | 0.44949 |
| [Learning to rank, tuned E5 75% and TF-IDF 25%](EXPERIMENTS.md#learning-to-rank) | 0.6685 | 0.8695 | 0.67620 |
| [Field and passage matching](EXPERIMENTS.md#selecting-evidence-for-the-top-20) | 0.7425 | 0.9040 | 0.74710 |
| **Submitted model** | **0.8540** | **0.9500** | **0.89727** |
| [Expanded candidates](EXPERIMENTS.md#larger-candidate-pool-validation-only) | 0.8580 | 0.9660 | Not submitted |

The split holds out 2,000 of 20,000 labeled products. All 50,000 products remain searchable. Two paths return 100 candidates each. One reranks a wider search with BGE and the other compares catalog fields and selected passages. The final score combines the merged ranks with E5 scores, product attributes, predicted review statistics and comparisons to training reviews. Unlabeled test queries contribute to training and to the adjustment for products that rank highly for multiple queries.

- `utils.py` loads the data, fixes seeds, splits products and writes the predictions.
- `score_bank.py` collects and combines the signals. `coupled.py` and `assignment.py` adjust for competition across queries.
- [Experiment notes](EXPERIMENTS.md) give baseline commands, training settings, comparisons and the documented fine-tuning sources for E5, MiniLM and BGE. All review processing runs locally on the execution machine.

## Report analysis

After GPU training and score extraction, run the following to compare the original 100- and 300-candidate rankings with the final system, repeat the ablations and compute the two case studies. The extra BGE validation step scores up to 300 candidates. It does not retrain BGE.

```bash
python bge.py --output-dir ./baseline --stage validate --negatives 15 --top-k 300
python bge_fusion.py --output-dir ./baseline --models 15
python report_results.py ./project_release ./features/validation.npz ./baseline/fusion_15/top300_after_rrf1.csv
```
