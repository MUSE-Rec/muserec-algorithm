# Individual experiments and controls

[Quick start](../README.md) · [中文复现指南](reproduction.zh-CN.md)

The examples below show how to run individual components and the legacy Beauty cohorts. For the report protocols, use `reproduce.py` with `mindf` or `beautyfull`.

## 1. Install

Use Python 3.11. The reference environment used PyTorch 2.7.0 with CUDA 11.8. Install the PyTorch wheel appropriate for your CUDA environment before the remaining dependencies. For example, for CUDA 11.8:

```bash
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pytest -q
```

The included tests use synthetic data and run without a GPU. The UID-only smoke check can use CPU. SID and joint training use Llama-3-8B for item embeddings and are intended for a CUDA GPU with enough memory for the model. The Llama checkpoint is loaded using the Hugging Face cache or an account with approved access to `meta-llama/Meta-Llama-3-8B`. With a complete local cache, set `HF_HUB_OFFLINE=1` for an offline run. Select the GPU with `--device cuda:N` using its visible PyTorch index.

## 2. Configure and prepare data

Copy `.data.example` to `.data` and fill in the paths for the datasets you use. Each command runs from the extracted archive root. For pretrained recommender backbones, also copy `.model.example` to `.model` and set the desired aliases. The scratch recommender does not need a `.model` file.

| Selector | Source and protocol |
| --- | --- |
| `beauty` | Amazon 2018 All Beauty. Place `All_Beauty.json.gz` and `meta_All_Beauty.json.gz` in the configured directory. This retains the original split and item vocabulary. Compilation skips histories that cannot supply a next-item target. |
| `beautynew` | Amazon 2014 Beauty 5-core. Place [reviews_Beauty_5.json.gz](https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Beauty_5.json.gz) and [meta_Beauty.json.gz](https://mcauleylab.ucsd.edu/public_datasets/data/amazon/categoryFiles/meta_Beauty.json.gz) in the configured directory. |
| `beautyfull` | Amazon Beauty 2014 5-core. Use all reviews with chronological leave-two-out per user. |
| `mind`, `mindf` | MIND news and click data. The configured directory contains `train/news.tsv` and `train/behaviors.tsv`. The full variant `mindf` falls back to the `mind` path. |
| `recifvideo`, `recifadsall` | RecIF video and ad inputs. Configure `recif` with `onerec_bench_release.parquet` and `pid2caption.parquet`. Selectors using the official benchmark test require the matching files under `benchmark_data/`. RecIF pretrained embedding adapters use the supplied `embeddings/` files. |

`beautynew` keeps ratings of at least 4 for items with usable titles. It selects the 2,880 most frequent items by positive review count, breaking ties by ASIN, then deterministically samples up to 5,047 users with at least four in-catalog interactions. It retains each selected user's most recent 19 interactions and uses a 90/2/8 user split.

```bash
cp .data.example .data
# Edit the raw data paths in .data before continuing.
python formatter.py --data beautynew
python processor.py --data beautynew
```

The processor can build missing formatted artifacts automatically.

## 3. Run training and evaluation

Set `DATA=beauty` for the original protocol or `DATA=beautynew` for the denser cohort. These examples use seed 42, effective batch size 64, and the original scratch architecture. They select checkpoints using the existing validation NDCG@10 and loss rule, then evaluate on the held-out test split.

```bash
DATA=beautynew
DEVICE=cuda:0

# One validation batch to check paths and compilation before training.
python trainer.py --config config/trainer/uid.yaml --data "$DATA" \
  --model scratch --device cpu --valid_only 1

# UID-only baseline.
python trainer.py --config config/trainer/uid.yaml --data "$DATA" \
  --model scratch --device "$DEVICE" --seed 42 --maxitems 256 \
  --batch_size 64 --main_metric 'ndcg@10|loss'

# SID-only baseline. The first run prepares and caches content vectors and RQ-VAE codes.
python trainer.py --config config/trainer/sid-content.yaml --data "$DATA" \
  --model scratch --device "$DEVICE" --seed 42 --maxitems 256 \
  --batch_size 16 --accumulate_batch 4 --sid_codebook_size 128 \
  --main_metric 'ndcg@10|loss'

# Joint MUSERec with fixed, equally weighted fusion and 20 candidates per branch.
python trainer.py --config config/trainer/sid-uid-content-multi-decoder.yaml \
  --data "$DATA" --model scratch --device "$DEVICE" --seed 42 --maxitems 256 \
  --batch_size 16 --accumulate_batch 4 --sid_codebook_size 128 \
  --representation_pair_bias true --representation_pair_bias_mode head \
  --representation_pair_bias_residual_scale 0.03 --multi_candidate_topk 20 \
  --multi_uid_weight 0.5 --main_metric 'ndcg@10|loss'
```

The trainer logs the resolved run directory and writes `best.pt`, `train.log`, and `meta.json` under `artifacts/trained/<dataset>/<signature>/<seed>/train/`. Read `test_metrics` from the metadata. For checkpoint-only evaluation, repeat the matching training command with `--test_only true --load_ckpt /path/to/best.pt`. Keep the checkpoint and its neighboring `meta.json` together.

For the independent-fusion control, use the UID-only and SID-only checkpoints trained on the same dataset and split:

```bash
python independent_decoder_fusion.py \
  --uid-checkpoint /path/to/uid/best.pt --sid-checkpoint /path/to/sid/best.pt \
  --split test --sid-decoding sequential --candidate-topk 20 --output-topk 20 \
  --fusion-methods fixed --fixed-uid-weight 0.5 \
  --uid-device cuda:0 --sid-device cuda:0 --output artifacts/independent_fusion.json
```

Repeat training with additional seeds for multi-seed results. One run provides a single-seed comparison.

## 4. Source map

| Path | Role |
| --- | --- |
| `formatter.py`, `processor.py`, `formatters/`, `processors/` | Raw dataset adapters and reproducible split construction. |
| `embedder.py`, `quantizer.py`, `clusterer.py`, `compiler.py` | Content vectors, semantic codes, optional hierarchical UID assets, and compiled model inputs. |
| `trainer.py`, `core/`, `models/`, `config/` | Model implementation, training, evaluation, and reusable profiles. |
| `evaluate.py`, `core/cached_decoding.py` | Shared history cache, constrained SID search, candidate rescoring and validation-only calibration. |
| `independent_decoder_fusion.py` | Independent-fusion control. |
| `utils/`, `tests/` | Configuration and cache infrastructure, plus focused regression tests. |

The release includes the scratch recommender and dataset adapters. The industrial RecIF-1B training stack, external baseline implementations, CUDA Graph latency harness, raw data and weights are outside the release.
