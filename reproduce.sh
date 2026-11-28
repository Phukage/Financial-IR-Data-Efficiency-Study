#!/usr/bin/env bash
set -e

echo "=== Step 1: Install dependencies ==="
pip install -r requirements.txt

echo "=== Step 2: Download FiQA and build BM25 index ==="
python run_bm25.py --config config.yaml

echo "=== Step 3: Run all fine-tuning experiments ==="
python run_all_experiments.py --config config.yaml --mode both
python run_finetune.py --config config.yaml --mode pretrained

echo "=== Step 4: Run local RankZephyr reranking baselines ==="
python run_llm.py --config config.yaml --mode zeroshot
python run_llm.py --config config.yaml --mode fewshot

echo "=== Step 5: Evaluate all systems ==="
python run_eval.py --config config.yaml

echo "=== Step 6: Generate figures and analysis ==="
python run_analysis.py --config config.yaml

echo "=== Done. Results in results/aggregated_results.csv ==="
echo "=== Figures in figures/ ==="
