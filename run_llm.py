from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
from tqdm import tqdm

from src.config import load_config, parse_cli_overrides
from src.data import download_fiqa, load_test_set
from src.evaluate import compute_metrics, compute_per_query_scores
from src.llm_reranker import load_llm_reranker, sliding_window_rerank
from src.retrieval import load_candidates
from src.utils import configure_logging, set_seed, write_json


def main() -> None:
    """Run a local RankZephyr reranking baseline on FiQA test queries."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--mode", choices=["zeroshot", "fewshot"], required=True)
    args, unknown = parser.parse_known_args()
    overrides = parse_cli_overrides(unknown)
    CONFIG = load_config(args.config, overrides)
    configure_logging(Path(CONFIG["paths"]["results_dir"]) / "run.log")
    set_seed(42)
    logger = logging.getLogger("run_llm")
    llm_cfg = CONFIG["llm"]
    if torch.cuda.is_available():
        free_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        if free_gb < 12:
            logger.warning("GPU has %.1f GB. RankZephyr may OOM. Consider float16 or a smaller window_size.", free_gb)
    device = llm_cfg["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_llm_reranker(llm_cfg["model"], device, llm_cfg["dtype"])
    data_dir = CONFIG["paths"]["data_dir"]
    corpus_train, queries_train, qrels_train = download_fiqa(data_dir)
    corpus_test, queries_test, qrels_test = load_test_set(data_dir)
    corpus = {**corpus_train, **corpus_test}
    passages = {pid: f"{doc.get('title', '')} {doc.get('text', '')}".strip() for pid, doc in corpus.items()}
    candidates = load_candidates(CONFIG["paths"]["candidates_path"])["test"]
    examples = []
    if args.mode == "fewshot":
        for qid, judgments in qrels_train.items():
            positive = [pid for pid, score in judgments.items() if score > 0 and pid in passages][:max(2, llm_cfg["fewshot_k"])]
            if len(positive) >= 2:
                examples.append({"query": queries_train[qid], "passages": [passages[pid] for pid in positive],
                                 "ranking": " > ".join(f"[{index}]" for index in range(1, len(positive) + 1))})
            if len(examples) >= int(llm_cfg["fewshot_k"]):
                break
    results = {}
    for qid, hits in tqdm(candidates.items(), desc=f"RankZephyr {args.mode}"):
        if qid in queries_test:
            results[qid] = dict(sliding_window_rerank(queries_test[qid], hits, passages, model, tokenizer,
                                                       int(llm_cfg["window_size"]), int(llm_cfg["step_size"]),
                                                       int(llm_cfg["max_new_tokens"]), examples if args.mode == "fewshot" else None))
    metrics = compute_metrics(results, qrels_test, CONFIG["eval"]["k_values"], CONFIG["eval"]["recall_k"])
    system = "llm_zeroshot" if args.mode == "zeroshot" else "llm_fewshot"
    output = Path(CONFIG["paths"]["results_dir"]) / "raw" / f"{system}_all_seed42.json"
    write_json({"system": system, "data_size": "all", "seed": 42, "lora_rank": None, "metrics": metrics,
                "per_query_ndcg": compute_per_query_scores(results, qrels_test, 10), "results": results}, output)
    logger.info("Saved %s results to %s", system, output)


if __name__ == "__main__":
    main()
