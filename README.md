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
