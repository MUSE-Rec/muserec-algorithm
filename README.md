# MUSERec

**Beyond Single Identifiers: Learning with Complementary Representations for Generative Recommendation**

[Project page](https://muse-rec.github.io/) · [Paper](https://muse-rec.github.io/MUSERec.pdf) · [中文复现指南](docs/reproduction.zh-CN.md) · [Individual experiments](docs/experiments.md)

Qijiong Liu¹, Zhongzhou Liu², Guoyuan An², Peiyan Zhang², Wei Guo², Yong Liu², Xiao-Ming Wu¹<br>
¹ The Hong Kong Polytechnic University · ² Huawei

MUSERec encodes item identity, semantic codes and dense content in a shared causal Transformer. Two heads predict the next item from one marker. Each head can propose items and rescore candidates found by the other head.

## 1. Check your installation on CPU

Run commands from the repository root. The offline checks use synthetic data and randomly initialized weights. The full runs need a CUDA GPU, the datasets and access to [Meta-Llama-3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B) for frozen title embeddings.

```bash
git clone https://github.com/muse-rec/muserec-algorithm.git
cd muserec-algorithm
python3.11 -m venv .venv
source .venv/bin/activate
# For a CUDA-specific wheel, install torch 2.7.0 for your system before this step.
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q
python smoke.py
```

The smoke test builds 400 synthetic user histories, trains a small UID model for one epoch, restores its best checkpoint and evaluates it. It uses a temporary directory. The test suite also checks joint prompt alignment, cache equivalence and learned ranking with a tiny Transformer.

## 2. Prepare the data

Copy `.data.example` to `.data`. Uncomment the entries for your datasets and set absolute paths. Keep the raw files in the layout below.

```text
mind = /datasets/MIND
beautyfull = /datasets/Beauty2014
```

| Selector | Inputs relative to the configured directory | Split check |
|---|---|---|
| `mindf` | [MIND small](https://msnews.github.io/) training files under `train/news.tsv` and `train/behaviors.tsv` | 39,927 train, 202 validation, 202 test users |
| `beautyfull` | [Amazon Beauty 2014](https://mcauleylab.ucsd.edu/public_datasets/data/amazon/index_2014.html) files `reviews_Beauty_5.json.gz` and `meta_Beauty.json.gz` | 22,363 users, 12,101 products, 198,502 reviews |

```bash
python processor.py --data mindf
python processor.py --data beautyfull
```

Run only the commands for datasets you have. The processor builds missing formatted data. MIND uses disjoint users. BeautyFull retains all ratings and holds out each user's last two reviews for validation and testing, in that order. The selectors `beauty` and `beautynew` refer to older protocols.

## 3. Train and evaluate

Log in with `hf auth login` after obtaining model access or use an existing local Hugging Face cache. The scratch recommender has four layers and hidden width 256. It trains separately from the frozen title encoder. The first run builds title embeddings, RQ-VAE codes and compiled histories.

```bash
# Inspect the resolved commands without training or downloading data.
python reproduce.py --data mindf --dry-run

# One run, then the five-seed profiles from the report.
python reproduce.py --data mindf --device cuda:0 --seeds 42
python reproduce.py --data mindf --device cuda:0 --seeds 42 43 44 45 46
python reproduce.py --data beautyfull --device cuda:0 --seeds 42 43 44 45 46
```

Add `--eval-only` to reuse existing checkpoints. Each dataset writes a JSON file such as `artifacts/mindf-42-43-44-45-46.json`. It includes every seed, the mean and the sample standard deviation of NDCG and Recall at 5, 10 and 20. A single seed has a null standard deviation. Keep `best.pt`, its sibling `meta.json` and the associated compiled artifacts together.

## 4. Compare with the paper

Reference NDCG@10 from the [ranking table](https://muse-rec.github.io/MUSERec.pdf#page=8), averaged over five seeds. These figures are comparison targets. Newly trained models can vary with hardware, kernel versions and the RQ-VAE export.

| Dataset | UID head | SID head | Fixed fusion | Learned fusion |
|---|---:|---:|---:|---:|
| MIND | .0932 ± .0061 | .0868 ± .0053 | .1016 ± .0076 | — |
| BeautyFull | .0341 ± .0007 | .0162 ± .0008 | .0303 ± .0006 | .0358 ± .0011 |

Use the fixed run for the single-head columns. The report evaluator retrieves up to 20 items per branch and deduplicates the union. The fixed rule averages standardized scores. BeautyFull's additional learned run uses position-specific beam normalization and fits a gradient-boosted ranker only on validation queries with a retrieved positive. All test queries count. For the paper comparison use the JSON from `reproduce.py`, since the trainer also logs metrics under its checkpoint-selection settings.

See [experiments](docs/experiments.md) for baselines and the source map. This release covers the scratch models. The industrial RecIF-1B pipeline, private checkpoints and latency benchmarking harness are excluded.
