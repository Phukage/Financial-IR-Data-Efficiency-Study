from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.config import load_config, parse_cli_overrides
from src.data import download_fiqa, load_test_set
from src.evaluate import compute_metrics
from src.retrieval import index_corpus, retrieve_bm25, save_candidates
from src.utils import configure_logging, set_seed


def main() -> None:
    """Download FiQA and build fixed BM25 candidate pools."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args, unknown = parser.parse_known_args()
    overrides = parse_cli_overrides(unknown)
    CONFIG = load_config(args.config, overrides)
    configure_logging(Path(CONFIG["paths"]["results_dir"]) / "run.log")
    set_seed(42)
    logger = logging.getLogger("run_bm25")
    data_dir = CONFIG["paths"]["data_dir"]
    train_corpus, train_queries, qrels_train = download_fiqa(data_dir)
    test_corpus, test_queries, qrels_test = load_test_set(data_dir)
    corpus = {**train_corpus, **test_corpus}
    index_dir = str(Path(data_dir) / "pyserini_index")
    index_corpus(corpus, index_dir, int(CONFIG["bm25"]["threads"]), str(Path(data_dir) / "pyserini_corpus"))
    candidates = {"train": retrieve_bm25(train_queries, index_dir, int(CONFIG["bm25"]["top_k"])),
                  "test": retrieve_bm25(test_queries, index_dir, int(CONFIG["bm25"]["top_k"]))}
    save_candidates(candidates, CONFIG["paths"]["candidates_path"])
    test_results = {qid: {pid: score for pid, score in hits if pid} for qid, hits in candidates["test"].items()}
    metrics = compute_metrics(test_results, qrels_test, CONFIG["eval"]["k_values"], CONFIG["eval"]["recall_k"])
    recall = metrics[f"Recall@{CONFIG['eval']['recall_k']}"]
    logger.info("Candidates saved to %s. Train queries: %d, Test queries: %d", CONFIG["paths"]["candidates_path"], len(train_queries), len(test_queries))
    logger.info("BM25 Recall@100: %.3f", recall)
    if abs(recall - 0.74) > 0.05:
        logger.warning("WARNING: BM25 Recall@100 = %.3f, expected ~0.74. Check BM25 parameters.", recall)


if __name__ == "__main__":
    main()
