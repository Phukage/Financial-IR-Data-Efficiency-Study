from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from tqdm import tqdm

from src.config import load_config, parse_cli_overrides
from src.utils import configure_logging, set_seed


def generate_jobs(config: dict[str, Any], mode: str) -> list[dict[str, Any]]:
    """Build the complete experiment job list before running anything."""
    jobs = []
    for size in config["experiment"]["data_sizes"]:
        for seed in config["experiment"]["seeds"]:
            if mode in ("full", "both"):
                jobs.append({"mode": "full", "size": size, "seed": seed, "rank": None})
            if mode in ("lora", "both"):
                for rank in config["lora_ft"]["ranks"]:
                    jobs.append({"mode": "lora", "size": size, "seed": seed, "rank": rank})
    return jobs


def _output_path(job: dict[str, Any], results_dir: str) -> Path:
    """Return the expected raw result path for one job."""
    system = "full_ft" if job["mode"] == "full" else "lora_ft"
    suffix = f"_{system}_{job['size']}_seed{job['seed']}"
    if job["rank"] is not None:
        suffix += f"_r{job['rank']}"
    return Path(results_dir) / "raw" / f"{suffix.lstrip('_')}.json"


def run_job(job: dict[str, Any], config_path: str, overrides: list[str] | None = None) -> bool:
    """Run one fine-tuning subprocess and report whether it succeeded."""
    command = [sys.executable, "run_finetune.py", "--config", config_path, "--mode", job["mode"], "--size", str(job["size"]), "--seed", str(job["seed"])]
    if job["rank"] is not None:
        command.extend(["--rank", str(job["rank"])])
    command.extend(overrides or [])
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        logging.getLogger(__name__).error("FAILED: %s\n%s", job, result.stderr)
        return False
    return True


def main() -> None:
    """Generate, execute, and summarize the configured training jobs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--mode", choices=["full", "lora", "both"], default="both")
    parser.add_argument("--dry-run", action="store_true")
    args, unknown = parser.parse_known_args()
    CONFIG = load_config(args.config, parse_cli_overrides(unknown))
    configure_logging(Path(CONFIG["paths"]["results_dir"]) / "run.log")
    set_seed(42)
    jobs = generate_jobs(CONFIG, args.mode)
    logger = logging.getLogger("run_all_experiments")
    logger.info("Generated %d jobs", len(jobs))
    if args.dry_run:
        for job in jobs:
            logger.info("Would run %s", job)
        return
    log_path = Path(CONFIG["paths"]["results_dir"]) / "job_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    failed = []
    completed = 0
    rank_scores: dict[tuple[str, int], list[tuple[float, int]]] = {}
    for job in tqdm(jobs, desc="Fine-tuning jobs"):
        output = _output_path(job, CONFIG["paths"]["results_dir"])
        if output.exists():
            logger.info("Skipping %s — already done", job)
            completed += 1
            if job["rank"] is not None:
                metadata = Path(CONFIG["paths"]["models_dir"]) / "lora_ft" / f"size{job['size']}_seed{job['seed']}_r{job['rank']}" / "metadata.json"
                if metadata.exists():
                    rank_scores.setdefault((str(job["size"]), int(job["seed"])), []).append((json.loads(metadata.read_text()).get("best_val_ndcg", -1), int(job["rank"])))
            continue
        started = time.time()
        success = run_job(job, args.config, unknown)
        duration = time.time() - started
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"job": job, "success": success, "duration_s": duration}) + "\n")
        if success:
            completed += 1
            if job["rank"] is not None:
                metadata = Path(CONFIG["paths"]["models_dir"]) / "lora_ft" / f"size{job['size']}_seed{job['seed']}_r{job['rank']}" / "metadata.json"
                if metadata.exists():
                    rank_scores.setdefault((str(job["size"]), int(job["seed"])), []).append((json.loads(metadata.read_text()).get("best_val_ndcg", -1), int(job["rank"])))
        else:
            failed.append(job)
    winners = {f"{size}_seed{seed}": max(values)[1] for (size, seed), values in rank_scores.items() if values}
    if winners:
        winner_path = Path(CONFIG["paths"]["results_dir"]) / "best_lora_ranks.json"
        winner_path.parent.mkdir(parents=True, exist_ok=True)
        winner_path.write_text(json.dumps(winners, indent=2), encoding="utf-8")
    logger.info("Completed %d/%d jobs. Failed: %s", completed, len(jobs), failed)


if __name__ == "__main__":
    main()
