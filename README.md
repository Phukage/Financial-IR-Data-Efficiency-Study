# ICAIF 2025 Agentic Retrieval Pipeline

## Overview

This repository contains our 2nd-place solution for the ICAIF 2025 Agentic Retrieval Challenge, focused on retrieving relevant financial documents and text chunks for question answering.

## Method

Our pipeline combines fine-tuned MiniLM dense retrieval with BM25L using reciprocal rank fusion. A cross-encoder reranks candidate chunks to produce the final ranking, alongside a document-type ranking component.

## Dataset

The official dataset is available on [Kaggle](https://www.kaggle.com/competitions/acm-icaif-25-ai-agentic-retrieval-grand-challenge/data).

## Code

- `two_stage_pipeline.py`: Hybrid retrieval, candidate selection, and cross-encoder reranking.
- `inference_submission.py`: Document-type and chunk ranking for submission generation.
- `data_util.py`: Data parsing, chunking, and retrieval metrics.
- `finetune_retriever.py`: Retriever fine-tuning.
- `finetune_reranker*.py`, `finetune_raranker*.py`, and `train_*.py`: Reranker and ranking model variants.
- `agentic_llm_baseline.py`: LLM-based retrieval baseline.

## FiQA Data-Efficiency Study

The standalone experiment pipeline in this repository reproduces a FiQA-2018 reranking study. It downloads the BEIR dataset, builds one BM25 top-100 pool, trains MiniLM cross encoders with full fine-tuning and LoRA, runs local RankZephyr zero-shot and few-shot reranking, and writes evaluation tables and figures.

### Setup and reproduction

Run these commands from the repository root:

```bash
bash reproduce.sh
```

The full run downloads models and data and can require substantial disk space, GPU memory, and time. To inspect the fine-tuning job plan without starting training:

```bash
python run_all_experiments.py --config config.yaml --mode both --dry-run
```

To run individual stages, use `run_bm25.py`, `run_finetune.py`, `run_llm.py`, `run_eval.py`, and `run_analysis.py`; each accepts `--config config.yaml`. RankZephyr is loaded locally with HuggingFace Transformers, so no API key is used. The configured default uses bfloat16; change `llm.dtype` and `llm.window_size` in `config.yaml` for hardware with less memory.

### Expected outputs

The pipeline writes candidate pools under `data/candidates/`, checkpoints under `models/`, individual metrics under `results/raw/`, the combined table to `results/aggregated_results.csv`, and figures under `figures/`. The BEIR baseline file contains approximate published values provided by the study brief; verify them against the source paper before using them in a publication.

### References

- FiQA-2018 financial question answering benchmark, distributed in the [BEIR dataset collection](https://github.com/beir-cellar/beir).
- Thakur, N. et al. “BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.” NeurIPS 2021. [Paper](https://arxiv.org/abs/2104.08663).
- Sun, W. et al. “Is ChatGPT Good at Search? Investigating Large Language Models as Re-ranking Agents.” 2023. [Paper](https://arxiv.org/abs/2304.09542).
