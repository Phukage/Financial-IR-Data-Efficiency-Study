# Financial IR Data-Efficiency Study

This repository contains a reproducible FiQA-2018 reranking study built on the BEIR benchmark. It creates one BM25 top-100 candidate pool, compares pretrained and fine-tuned MiniLM cross-encoders (full fine-tuning and LoRA), and runs local RankZephyr zero-shot and few-shot reranking. Evaluation reports nDCG@10, MAP@10, MRR@10, and Recall@100.

## Setup

Use Python with the pinned dependencies in `requirements.txt`. Pyserini and the local 7B RankZephyr model have substantial system and GPU requirements. The configured LLM uses bfloat16; change `llm.dtype` and `llm.window_size` in `config.yaml` if your hardware needs different settings. The LLM runs locally and does not need an API key.

## Reproduce

Run from the repository root:

```bash
bash reproduce.sh
```

To review the fine-tuning job list without training:

```bash
python run_all_experiments.py --config config.yaml --mode both --dry-run
```

Each stage can also be run separately with its `run_*.py` script. Configuration values can be overridden with dotted keys, for example `--llm.window_size 10`.

## Outputs

The pipeline downloads FiQA under `data/fiqa/`, stores the combined train and test BM25 candidate pools in `data/candidates/bm25_top100.pkl`, and writes model checkpoints under `models/`. Per-run metrics are written to `results/raw/`; `run_eval.py` aggregates them into `results/aggregated_results.csv`. The analysis stage writes `learning_curves.png`, `query_difficulty.png`, and `cost_quality.png` under `figures/`, with query-level analysis data in `results/query_difficulty.csv`.

`results/reported_baselines.json` contains approximate BEIR values supplied by the project specification. Check these against the cited paper before using them in a publication. They are marked as reported results in the aggregated table, separate from experiments run by this repository.

## References

- Thakur, N. et al. “BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.” NeurIPS 2021. [Paper](https://arxiv.org/abs/2104.08663); [BEIR repository and datasets](https://github.com/beir-cellar/beir).
- Maia, M. et al. “WWW'18 Open Challenge: Financial Opinion Mining and Question Answering.” 2018. FiQA is distributed as part of the [BEIR dataset collection](https://github.com/beir-cellar/beir).
- Sun, W. et al. “Is ChatGPT Good at Search? Investigating Large Language Models as Re-ranking Agents.” 2023. [Paper](https://arxiv.org/abs/2304.09542).
