from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from src.config import load_config, parse_cli_overrides
from src.data import build_training_examples, download_fiqa, load_test_set, split_train_val, subsample_qrels
from src.evaluate import compute_metrics, compute_per_query_scores
from src.retrieval import load_candidates
from src.trainer import apply_lora, load_base_model, load_checkpoint, save_checkpoint, score_candidates, train_one_model
from src.utils import configure_logging, device_for_torch, set_seed, write_json


def main() -> None:
    """Train or evaluate one configured cross-encoder experiment."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--mode", choices=["full", "lora", "pretrained"], default="full")
    parser.add_argument("--size", default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--evaluate-checkpoint", action="store_true", help="Evaluate an existing checkpoint without retraining")
    args, unknown = parser.parse_known_args()
    overrides = parse_cli_overrides(unknown)
    CONFIG = load_config(args.config, overrides)
    configure_logging(Path(CONFIG["paths"]["results_dir"]) / "run.log")
    set_seed(args.seed)
    logger = logging.getLogger("run_finetune")
    data_dir = CONFIG["paths"]["data_dir"]
    corpus_train, queries_train, qrels_train = download_fiqa(data_dir)
    corpus_test, queries_test, qrels_test = load_test_set(data_dir)
    corpus = {**corpus_train, **corpus_test}
    candidate_splits = load_candidates(CONFIG["paths"]["candidates_path"])
    fixed_train, val_qrels = split_train_val(qrels_train, float(CONFIG["dataset"]["val_fraction"]), 42)
    val_queries = {qid: queries_train[qid] for qid in val_qrels if qid in queries_train}
    val_candidates = {qid: candidate_splits["train"].get(qid, []) for qid in val_qrels}
    test_candidates = candidate_splits["test"]
    device = device_for_torch()
    model, tokenizer = load_base_model(CONFIG["model"]["base_model"], device)
    system = "pretrained" if args.mode == "pretrained" else ("full_ft" if args.mode == "full" else "lora_ft")
    data_size = "all" if args.mode == "pretrained" else args.size
    rank = None if args.mode != "lora" else args.rank
    best_val = None
    if args.mode != "pretrained":
        if args.mode == "lora":
            model = apply_lora(model, {"r": args.rank, "alpha_mult": CONFIG["lora_ft"]["lora_alpha_mult"],
                                       "target_modules": CONFIG["lora_ft"]["target_modules"], "dropout": CONFIG["lora_ft"]["lora_dropout"], "bias": CONFIG["lora_ft"]["bias"]})
            train_cfg = {**CONFIG["lora_ft"], "max_length": CONFIG["model"]["max_length"]}
            checkpoint = Path(CONFIG["paths"]["models_dir"]) / "lora_ft" / f"size{args.size}_seed{args.seed}_r{args.rank}"
        else:
            train_cfg = {**CONFIG["full_ft"], "max_length": CONFIG["model"]["max_length"]}
            checkpoint = Path(CONFIG["paths"]["models_dir"]) / "full_ft" / f"size{args.size}_seed{args.seed}"
        if args.evaluate_checkpoint:
            if not checkpoint.is_dir():
                raise FileNotFoundError(f"Checkpoint not found at {checkpoint.resolve()}.")
            model = load_checkpoint(model, checkpoint)
            metadata_path = checkpoint / "metadata.json"
            if metadata_path.exists():
                best_val = json.loads(metadata_path.read_text(encoding="utf-8")).get("best_val_ndcg")
            logger.info("Loaded existing checkpoint from %s without retraining", checkpoint)
        else:
            train_qrels = subsample_qrels(fixed_train, args.size, args.seed)
            train_examples = build_training_examples(train_qrels, corpus, candidate_splits["train"],
                                                     int(CONFIG["experiment"]["negatives_per_positive"]), args.seed, queries_train,
                                                     {**qrels_train, **qrels_test})
            trained = train_one_model(model, tokenizer, train_examples, val_candidates, val_qrels, train_cfg, checkpoint,
                                      val_queries, corpus, device, args.seed)
            model, best_val = trained["model"], trained["best_val_ndcg"]
            meta = {key: trained[key] for key in ("best_val_ndcg", "best_epoch", "train_loss_history")}
            save_checkpoint(model, checkpoint, {**meta, "mode": args.mode, "size": args.size, "seed": args.seed, "rank": rank})
    elif args.evaluate_checkpoint:
        raise ValueError("--evaluate-checkpoint requires --mode full or --mode lora.")
    results = score_candidates(model, tokenizer, test_candidates, queries_test, corpus, device, int(CONFIG["model"]["max_length"]))
    metrics = compute_metrics(results, qrels_test, CONFIG["eval"]["k_values"], CONFIG["eval"]["recall_k"])
    raw_path = Path(CONFIG["paths"]["results_dir"]) / "raw" / (f"{system}_{data_size}_seed{args.seed}" + (f"_r{rank}" if rank is not None else "") + ".json")
    write_json({"system": system, "data_size": data_size, "seed": args.seed, "lora_rank": rank, "metrics": metrics,
                "val_ndcg": best_val, "per_query_ndcg": compute_per_query_scores(results, qrels_test, 10), "results": results}, raw_path)
    logger.info("Saved %s metrics to %s", system, raw_path)


if __name__ == "__main__":
    main()
