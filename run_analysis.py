from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from src.analyze import analyze_query_difficulty, categorize_queries, plot_cost_quality, plot_learning_curves
from src.config import load_config, parse_cli_overrides
from src.data import download_fiqa, load_test_set
from src.utils import configure_logging, set_seed


def main() -> None:
    """Create learning, query-difficulty, and cost-quality outputs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args, unknown = parser.parse_known_args()
    CONFIG = load_config(args.config, parse_cli_overrides(unknown))
    configure_logging(Path(CONFIG["paths"]["results_dir"]) / "run.log")
    set_seed(42)
    logger = logging.getLogger("run_analysis")
    results_dir = Path(CONFIG["paths"]["results_dir"])
    figures_dir = Path(CONFIG["paths"]["figures_dir"])
    aggregate = results_dir / "aggregated_results.csv"
    if not aggregate.exists():
        raise FileNotFoundError(f"Aggregated results not found at {aggregate.resolve()}.\nRun: python run_eval.py --config config.yaml")
    frame = pd.read_csv(aggregate)
    plot_learning_curves(str(aggregate), str(figures_dir / "learning_curves.png"), CONFIG["paths"]["reported_baselines"])
    logger.info("Saved learning curve to %s", figures_dir / "learning_curves.png")
    _, train_queries, _ = download_fiqa(CONFIG["paths"]["data_dir"])
    _, test_queries, _ = load_test_set(CONFIG["paths"]["data_dir"])
    categories = categorize_queries(test_queries)
    raw_dir = results_dir / "raw"
    system_scores = {}
    for system in ("full_ft", "llm_zeroshot"):
        files = sorted(raw_dir.glob(f"{system}_*.json"))
        if files:
            records = [json.loads(path.read_text(encoding="utf-8")) for path in files]
            if system == "full_ft":
                records = [record for record in records if str(record.get("data_size")) == "all"]
            query_scores: dict[str, list[float]] = {}
            for record in records:
                for qid, score in record.get("per_query_ndcg", {}).items():
                    query_scores.setdefault(qid, []).append(float(score))
            system_scores["Full-FT" if system == "full_ft" else "LLM-ZS"] = {qid: sum(scores) / len(scores) for qid, scores in query_scores.items()}
    if system_scores:
        analyze_query_difficulty(categories, system_scores, str(results_dir / "query_difficulty.csv"), str(figures_dir / "query_difficulty.png"))
    plot_cost_quality(frame, str(figures_dir / "cost_quality.png"))
    for system, fallback in (("llm_zeroshot", 0), ("llm_fewshot", 0)):
        if system not in frame.system.values:
            logger.info("No %s metrics found; its plot point will be omitted", system)
    display = frame[[column for column in ["system", "nDCG@10", "nDCG_std", "MAP@10", "MRR@10"] if column in frame]].copy()
    display["Cost/1Kq"] = display["system"].map({"llm_zeroshot": 0.0, "llm_fewshot": 0.0}).fillna(0.001)
    columns = list(display.columns)
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for _, row in display.iterrows():
        values = [f"{value:.4f}" if isinstance(value, float) and value == value else str(value) for value in row.tolist()]
        lines.append("| " + " | ".join(values) + " |")
    logger.info("\n%s", "\n".join(lines))


if __name__ == "__main__":
    main()
