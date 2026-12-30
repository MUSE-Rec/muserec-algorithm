# MUSERec 复现指南

[项目主页](https://muse-rec.github.io/) · [技术报告](https://muse-rec.github.io/MUSERec.pdf) · [英文入口](../README.md) · [单项实验](experiments.md)

建议先在自己的电脑上跑通第一层，再使用有 CUDA 的机器准备真实数据。以下命令从仓库根目录执行。

## 第一层 · 用 CPU 检查环境

```bash
git clone https://github.com/muse-rec/muserec-algorithm.git
cd muserec-algorithm
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q
python smoke.py
```

Windows PowerShell 中用 `.venv\Scripts\Activate.ps1` 激活环境。Linux GPU 机器建议先按 CUDA 环境安装 PyTorch 2.7.0，再安装其余依赖。用下面的命令确认实际可见的设备。

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```

`smoke.py` 会在临时目录生成 400 位用户、64 篇新闻，跑一轮小型 UID 模型，再加载最优权重做测试。看到 `CPU smoke test passed` 表明数据、训练、保存、回载和评估都可用。测试目录自动清理。合成数据的分数仅用于排错。另有 `tests/test_report.py` 检查联合输入、缓存与无缓存解码的一致性，以及融合计算。

## 第二层 · 准备数据

从 [MIND](https://msnews.github.io/) 获取小规模版本的训练文件，从 [Amazon 2014](https://mcauleylab.ucsd.edu/public_datasets/data/amazon/index_2014.html) 获取 Beauty 5-core 评论和商品元数据。可以先只做 MIND。下面是一个目录示例。

```text
/datasets/
├── MIND/train/
│   ├── news.tsv
│   └── behaviors.tsv
└── Beauty2014/
    ├── reviews_Beauty_5.json.gz
    └── meta_Beauty.json.gz
```

将 `.data.example` 复制成 `.data`，去掉对应行前的注释符，填入你机器上的绝对路径。

```text
mind = /datasets/MIND
beautyfull = /datasets/Beauty2014
```

```bash
python processor.py --data mindf
python processor.py --data beautyfull
```

| 数据集 | 如何划分 | 核对点 |
|---|---|---|
| MIND | `mindf` 读取 `mind` 路径，保留至少 5 次交互的用户，每人至多 256 条。按用户划分，验证和测试各预测最后一次点击 | 32,862 篇新闻，训练、验证、测试分别有 39,927、202、202 位用户 |
| BeautyFull | 保留全部评分，按时间排序，同时间按源文件行号排序。前 n−2 条训练，倒数第二条验证，最后一条测试 | 22,363 位用户、12,101 件商品、198,502 条评论 |

MIND 使用训练文件内的点击历史，直接用官方 dev 集会改变任务。BeautyFull 的两个文件保留 gzip 格式。旧选择器 `beauty` 和 `beautynew` 对应另外的实验协议。

## 第三层 · 单个种子训练与评估

先申请 [Llama-3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B) 访问权限，用 `hf auth login` 登录。有完整缓存时可以设置 `HF_HUB_OFFLINE=1`。冻结的标题编码器负责生成物品向量，推荐模型从头训练。首次运行会依次准备向量、RQ-VAE、SID 和模型输入。请为向量缓存和训练权重预留磁盘空间。

```bash
python reproduce.py --data mindf --seeds 42 --dry-run
python reproduce.py --data mindf --device cuda:0 --seeds 42
python reproduce.py --data beautyfull --device cuda:0 --seeds 42
```

`--dry-run` 打印训练命令和权重路径。真实运行后读 `artifacts/mindf-42.json` 或 `artifacts/beautyfull-42.json`。两套数据都使用 4 层、8 头、隐藏维 256 的 Transformer，有效批量为 64，最多 512 个输入位置。

| 配置 | MIND | BeautyFull |
|---|---|---|
| 每层码本容量 | 128 | 512 |
| RQ-VAE 导出依据 | 重建误差 | 碰撞率 |
| 注意力偏置的头残差系数 | 0.30 | 0.03 |
| 批量 × 累积步数 | 16 × 4 | 64 × 1 |
| 最终评分 | 固定融合 | 固定融合和学习式融合 |

完整历史按 `J → 三个语义码 → 消歧码 → UID → E → 内容向量 → SEP` 编码。下一件物品只输入预测标记 J。UID 头直接给物品打分，SID 头沿合法前缀搜索。评估时每个分支最多提出 20 个物品，去重后由两头重新打分。固定融合对两个分支分别做标准化再等权平均。学习式融合只用验证集拟合校准器，测试时也计入未召回目标的用户。

## 第四层 · 五个种子与论文对照

```bash
python reproduce.py --data mindf --device cuda:0 --seeds 42 43 44 45 46
python reproduce.py --data beautyfull --device cuda:0 --seeds 42 43 44 45 46
```

脚本依次执行各个种子。结果保存在 `artifacts/<数据集>-42-43-44-45-46.json`。在 `fixed` 或 `learned` 下，`runs` 存逐个种子的结果，`summary` 存均值和样本标准差。单个种子的标准差为 null。

```bash
python - <<'PY'
import json
from pathlib import Path
for path in Path("artifacts").glob("*-42-43-44-45-46.json"):
    for rule, result in json.loads(path.read_text()).items():
        for head, metrics in result["summary"].items():
            print(path.stem, rule, head)
            for name, v in metrics.items():
                print(name, round(v["mean"], 5), "±", round(v["sd"], 5))
PY
```

[论文第 8 页](https://muse-rec.github.io/MUSERec.pdf#page=8) 的 NDCG@10 参照值为 MIND 固定融合 0.1016 ± 0.0076，BeautyFull 学习式融合 0.0358 ± 0.0011。单头列读取固定融合运行的 `uid` 和 `sid`。两套数据每次测试只有一个正确物品，因此 Recall@K 和 HR@K 相等。对比时使用最终评估 JSON。训练日志包含选权重时的配置，MIND 选权重和最终评估的候选数、权重不同。

## 第五层 · 排错与二次开发

- **已有权重**。给原命令附加 `--eval-only`。单独评估可以用 `python evaluate.py /path/to/best.pt --device cuda:0 --fusion fixed --batch-size 8`。保留同目录的 `meta.json` 和对应数据产物。跨机器重建码本时需要保证每件物品的 SID 与权重匹配。
- **显存不足**。先区分标题编码、训练和评估。标题编码可提前执行 `python embedder.py --data mindf --model llama3 --device cuda:0 --batch_size 8`。训练可以按 dry-run 输出修改批量并同步调整梯度累积，评估可单独降低 `--batch-size`。改变训练参数后请用新运行对应的权重。
- **数值差异**。先核对数据版本、划分、物品顺序和 SID 码本，再比较种子及融合模式。重新训练码本、硬件或算子差异都可能让分数变化。
- **读代码**。从 `reproduce.py` 看配置，再读 `core/model.py` 的联合输入和损失、`core/cached_decoding.py` 的搜索及缓存、`evaluate.py` 的去重、校准与指标。
- **公开范围**。包含 MIND 和 BeautyFull 的核心模型与评估，数据、预训练权重、工业 RecIF-1B 训练系统和论文延迟测试工具需另行准备。
