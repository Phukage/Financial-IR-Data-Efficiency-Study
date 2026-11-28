from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import load_config, parse_cli_overrides
from src.evaluate import paired_ttest
from src.utils import configure_logging, set_seed


def _raw_rows(raw_dir: Path) -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, float]]]:
    """Load raw result JSON files into metric rows and per-query scores."""
    rows: list[dict[str, Any]] = []
    score_samples: dict[tuple[str, str], dict[str, list[float]]] = {}
    for path in sorted(raw_dir.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        metrics = record.get("metrics", {})
        row = {"system": record["system"], "data_size": record.get("data_size", "all"), "seed": record.get("seed"),
               "lora_rank": record.get("lora_rank"), "source": "our_run", **metrics}
        if "nDCG@10" in metrics:
            row["nDCG_std"] = 0.0
        rows.append(row)
        key = (record["system"], str(record.get("data_size", "all")))
        for qid, score in record.get("per_query_ndcg", {}).items():
            score_samples.setdefault(key, {}).setdefault(qid, []).append(float(score))
    per_query = {key: {qid: sum(values) / len(values) for qid, values in query_scores.items()}
                 for key, query_scores in score_samples.items()}
    return rows, per_query


def _select_best_lora(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only the LoRA rank with highest mean validation nDCG per data size."""
    rank_scores: dict[str, dict[int, list[float]]] = {}
    for row in rows:
        if row["system"] == "lora_ft" and row.get("lora_rank") is not None:
            rank_scores.setdefault(str(row["data_size"]), {}).setdefault(int(row["lora_rank"]), []).append(float(row.get("val_ndcg", -1)))
    winners = {size: max(scores, key=lambda rank: sum(scores[rank]) / len(scores[rank])) for size, scores in rank_scores.items() if scores}
    return [row for row in rows if row["system"] != "lora_ft" or row.get("lora_rank") is None or int(row["lora_rank"]) == winners.get(str(row["data_size"]), int(row["lora_rank"]))]


def main() -> None:
    """Aggregate raw experiment metrics and compare paired query scores."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args, unknown = parser.parse_known_args()
    CONFIG = load_config(args.config, parse_cli_overrides(unknown))
    configure_logging(Path(CONFIG["paths"]["results_dir"]) / "run.log")
    set_seed(42)
    results_dir = Path(CONFIG["paths"]["results_dir"])
    rows, per_query = _raw_rows(results_dir / "raw")
    if not rows:
        raise FileNotFoundError(f"No raw result files found at {(results_dir / 'raw').resolve()}.\nRun: python run_all_experiments.py --config config.yaml --mode both")
    for row in rows:
        file_path = results_dir / "raw" / (f"{row['system']}_{row['data_size']}_seed{row['seed']}" + (f"_r{row['lora_rank']}" if row.get("lora_rank") is not None else "") + ".json")
        record = json.loads(file_path.read_text())
        row["val_ndcg"] = record.get("val_ndcg")
    rows = _select_best_lora(rows)
    baseline_path = Path(CONFIG["paths"]["reported_baselines"])
    baselines = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else {}
    for name, record in baselines.items():
        rows.append({"system": name, "data_size": "reported", "seed": None, "lora_rank": None, "source": "reported",
                     "nDCG@10": record.get("nDCG@10"), "MAP@10": None, "MRR@10": None, "Recall@100": None, "nDCG_std": None})
    frame = pd.DataFrame(rows)
    grouped = frame[frame.source == "our_run"].groupby(["system", "data_size", "lora_rank"], dropna=False)
    summary = grouped.agg(seed=("seed", "count"), nDCG_mean=("nDCG@10", "mean"), nDCG_std=("nDCG@10", "std"), MAP_mean=("MAP@10", "mean"), MRR_mean=("MRR@10", "mean"), Recall_mean=("Recall@100", "mean")).reset_index()
    summary["source"] = "our_run"
    p_values = []
    for size in sorted({str(row["data_size"]) for row in rows if row["source"] == "our_run"}):
        full = per_query.get(("full_ft", size), {})
        llm = per_query.get(("llm_zeroshot", size), {}) or per_query.get(("llm_zeroshot", "all"), {})
        statistic, p_value = paired_ttest(full, llm) if full and llm else (float("nan"), float("nan"))
        p_values.append({"data_size": size, "paired_t": statistic, "paired_p": p_value})
    p_frame = pd.DataFrame(p_values)
    if not summary.empty and not p_frame.empty:
        summary = summary.merge(p_frame, on="data_size", how="left")
    summary = summary.rename(columns={"nDCG_mean": "nDCG@10", "MAP_mean": "MAP@10", "MRR_mean": "MRR@10", "Recall_mean": "Recall@100"})
    reported_rows = frame[frame.source == "reported"].copy()
    if not reported_rows.empty:
        summary = pd.concat([summary, reported_rows], ignore_index=True, sort=False)
    out = results_dir / "aggregated_results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out, index=False)
    logging.getLogger("run_eval").info("Reported baseline rows have source=reported; experiment rows have source=our_run.\n%s", summary.sort_values(["source", "system", "data_size"]).to_string(index=False))


if __name__ == "__main__":
    main()
