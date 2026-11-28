from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)


def categorize_queries(queries: dict[str, str]) -> dict[str, str]:
    """Assign query types using a simple heuristic classifier."""
    categories = {}
    # This is a heuristic classifier; manual review of a sample is recommended.
    for qid, text in queries.items():
        t = text.lower()
        if any(word in t for word in ["why", "should i", "would it", "is it better", "could", "what happens if", "when should"]):
            categories[qid] = "inferential"
        elif any(word in t for word in ["vs", "versus", "compared", "difference between", "which is", "better than"]):
            categories[qid] = "comparative"
        else:
            categories[qid] = "factual"
    return categories


def plot_learning_curves(aggregated_path: str, figure_path: str, reported_path: str) -> None:
    """Plot test nDCG learning curves for full fine-tuning and LoRA."""
    data = pd.read_csv(aggregated_path)
    plt.rcParams.update({"font.size": 11, "font.family": "serif"})
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for system, label, color, marker, linestyle in [("full_ft", "Full-FT", "tab:blue", "o", "-"), ("lora_ft", "LoRA-FT", "tab:orange", "s", "--")]:
        subset = data[data.system == system].copy()
        subset["numeric_size"] = pd.to_numeric(subset.data_size.replace({"all": 5500}), errors="coerce")
        grouped = subset.groupby("numeric_size").agg(mean=("nDCG@10", "mean"), std=("nDCG_std", "mean")).dropna(subset=["mean"]).sort_index()
        if not grouped.empty:
            ax.errorbar(grouped.index, grouped["mean"], yerr=grouped["std"].fillna(0), label=label, color=color, marker=marker, linestyle=linestyle, capsize=3)
    full = data[data.system == "full_ft"].copy()
    lora = data[data.system == "lora_ft"].copy()
    full["numeric_size"] = pd.to_numeric(full.data_size.replace({"all": 5500}), errors="coerce")
    lora["numeric_size"] = pd.to_numeric(lora.data_size.replace({"all": 5500}), errors="coerce")
    full = full.set_index("numeric_size").sort_index()
    lora = lora.set_index("numeric_size").sort_index()
    common = sorted(set(full.index) & set(lora.index))
    crossover = []
    for left, right in zip(common, common[1:]):
        delta_left = float(full.loc[left, "nDCG@10"].mean()) - float(lora.loc[left, "nDCG@10"].mean())
        delta_right = float(full.loc[right, "nDCG@10"].mean()) - float(lora.loc[right, "nDCG@10"].mean())
        if delta_left == 0 or delta_left * delta_right < 0:
            crossover.append(right)
    for value in crossover:
        ax.axvline(value, color="black", linestyle=":", alpha=0.6)
        ax.annotate(f"N* = {int(value)}", (value, 0.98), xycoords=("data", "axes fraction"), rotation=90, va="top", ha="right")
    for name, label, color, style in [("llm_zeroshot", "LLM-ZS", "gray", "--"), ("llm_fewshot", "LLM-FS", "gray", ":"), ("pretrained", "MiniLM-Pretrained", "tab:red", "-.")]:
        row = data[data.system == name]
        if row.empty and name == "MiniLM-Pretrained":
            value = None
        else:
            value = float(row["nDCG@10"].mean()) if not row.empty else None
        if value is not None:
            ax.axhline(value, label=label, color=color, linestyle=style)
    ax.set_xscale("log")
    ax.set_xticks([50, 200, 500, 2000, 5500], labels=["50", "200", "500", "2,000", "5,500"])
    ax.set_xlabel("Training set size (labeled examples)")
    ax.set_ylabel("nDCG@10 (FiQA-2018 test set)")
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    target = Path(figure_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=300)
    plt.close(fig)


def analyze_query_difficulty(categories: dict[str, str], per_query_systems: dict[str, dict[str, float]], csv_path: str, figure_path: str) -> pd.DataFrame:
    """Summarize query-level nDCG by heuristic query category and save a chart."""
    rows = [{"qid": qid, "category": category, "system": system, "nDCG@10": scores[qid]}
            for qid, category in categories.items() for system, scores in per_query_systems.items() if qid in scores]
    frame = pd.DataFrame(rows)
    frame.to_csv(csv_path, index=False)
    summary = frame.groupby(["system", "category"])["nDCG@10"].agg(["mean", "std"]).reset_index()
    pivot = summary.pivot(index="category", columns="system", values="mean").reindex(["factual", "comparative", "inferential"])
    errors = summary.pivot(index="category", columns="system", values="std").reindex(pivot.index)
    ax = pivot.plot(kind="bar", yerr=errors, capsize=3, figsize=(7, 4.5), color=["tab:blue", "tab:orange"][:len(pivot.columns)])
    ax.set_ylabel("Mean nDCG@10")
    ax.set_xlabel("Query type")
    ax.grid(axis="y", alpha=0.3)
    ax.figure.tight_layout()
    Path(figure_path).parent.mkdir(parents=True, exist_ok=True)
    ax.figure.savefig(figure_path, dpi=300)
    plt.close(ax.figure)
    return summary


def plot_cost_quality(results: pd.DataFrame, figure_path: str) -> None:
    """Plot cost-quality points and connect the non-dominated frontier."""
    costs = {"BM25": 0.001, "pretrained": 0.001, "full_ft": 0.001, "lora_ft": 0.001, "llm_zeroshot": 0.0, "llm_fewshot": 0.0}
    rows = []
    for system, group in results.groupby("system"):
        if system not in costs:
            continue
        if "data_size" in group:
            if system in {"full_ft", "lora_ft", "pretrained", "llm_zeroshot", "llm_fewshot"}:
                group = group[group["data_size"].astype(str) == "all"]
            elif system == "BM25":
                group = group[group["data_size"].astype(str) == "reported"]
        if not group.empty:
            rows.append((system, max(costs[system], 0.001), float(group["nDCG@10"].mean())))
    if not rows:
        LOGGER.warning("No cost-quality rows are available")
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for system, cost, quality in rows:
        ax.scatter(cost, quality)
        ax.annotate(system, (cost, quality), xytext=(4, 4), textcoords="offset points")
    frontier = sorted([(cost, quality) for _, cost, quality in rows if not any(c <= cost and q >= quality and (c < cost or q > quality) for _, c, q in rows)])
    if len(frontier) > 1:
        ax.plot([point[0] for point in frontier], [point[1] for point in frontier], color="black", linestyle="--")
    ax.set_xscale("log")
    ax.set_xlabel("Inference cost per 1,000 queries (USD)")
    ax.set_ylabel("nDCG@10 (test set)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    Path(figure_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=300)
    plt.close(fig)
