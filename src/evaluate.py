from __future__ import annotations

from typing import Any

import numpy as np
from beir.retrieval.evaluation import EvaluateRetrieval
from scipy.stats import ttest_rel


def dcg(relevances: list[float], k: int) -> float:
    """Compute discounted cumulative gain at k."""
    values = np.asarray(relevances[:k], dtype=float)
    if values.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, values.size + 2))
    return float(np.sum(values / discounts))


def ndcg_at_k(ranked_pids: list[str], qrel: dict[str, int], k: int = 10) -> float:
    """Compute normalized discounted cumulative gain for one query."""
    actual = dcg([float(qrel.get(pid, 0)) for pid in ranked_pids], k)
    ideal = dcg(sorted((float(value) for value in qrel.values()), reverse=True), k)
    return actual / ideal if ideal else 0.0


def compute_metrics(results: dict[str, dict[str, float]], qrels: dict[str, dict[str, int]], k_values: list[int] | None = None, recall_k: int = 100) -> dict[str, float]:
    """Return standard BEIR ranking metrics."""
    ks = k_values or [10]
    evaluator = EvaluateRetrieval()
    ndcg, map_, recall, _precision = evaluator.evaluate(qrels, results, sorted(set([recall_k, *ks])))
    mrr = evaluator.evaluate_custom(qrels, results, ks, metric="mrr")
    metrics = {f"nDCG@{k}": float(ndcg[f"NDCG@{k}"]) for k in ks}
    metrics.update({f"MAP@{k}": float(map_[f"MAP@{k}"]) for k in ks})
    metrics.update({f"MRR@{k}": float(mrr[f"MRR@{k}"]) for k in ks})
    metrics[f"Recall@{recall_k}"] = float(recall[f"Recall@{recall_k}"])
    return metrics


def compute_per_query_scores(results: dict[str, dict[str, float]], qrels: dict[str, dict[str, int]], k: int = 10) -> dict[str, float]:
    """Return per-query nDCG values aligned to the qrels query set."""
    return {qid: ndcg_at_k(sorted(results.get(qid, {}), key=results.get(qid, {}).get, reverse=True), qrel, k)
            for qid, qrel in qrels.items()}


def compute_ndcg(results: dict[str, dict[str, float]], qrels: dict[str, dict[str, int]], k: int = 10) -> float:
    """Return mean nDCG@k across judged queries."""
    scores = compute_per_query_scores(results, qrels, k)
    return float(np.mean(list(scores.values()))) if scores else 0.0


def paired_ttest(scores_a: dict[str, float], scores_b: dict[str, float]) -> tuple[float, float]:
    """Run a paired two-sided t-test over shared query identifiers."""
    qids = sorted(set(scores_a) & set(scores_b))
    if len(qids) < 2:
        return float("nan"), float("nan")
    statistic, p_value = ttest_rel([scores_a[qid] for qid in qids], [scores_b[qid] for qid in qids])
    return float(statistic), float(p_value)
