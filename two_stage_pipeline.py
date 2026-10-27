#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Two-Stage Chunk Reranking Pipeline
----------------------------------
Stage 1: Hybrid retrieval (Dense + BM25 + RRF)
Stage 2: Cross-Encoder reranking
Evaluation: MAP@K, Acc@1, MRR@K, nDCG@K
"""

import json
import argparse
import numpy as np
from typing import List, Dict, Any
from collections import defaultdict
from math import log2
from tqdm import tqdm

import torch
from sentence_transformers import SentenceTransformer, CrossEncoder, util
from transformers import AutoTokenizer
from rank_bm25 import BM25L
import pdb
from data_util import *



def prepare_stage2_input_from_val(
    records,
    tokenizer_name: str = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
    max_len: int = 400,
    overlap: int = 80,
    max_subchunks_per_chunk: int = 2,
    candidate_chunk_depth: int = 100
):
    from transformers import AutoTokenizer

    # Load tokenizer; fall back if the specified one is unavailable
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    except OSError:
        print(f"Warning: Could not load tokenizer '{tokenizer_name}'. Falling back to 'bert-base-uncased'.")
        tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    results = []
    for rec in tqdm(records, desc="Preparing Stage 2 input from validation"):
        query = extract_question(rec["messages"][0]["content"])
        chunks = extract_chunks_as_strings(rec["messages"][0]["content"])
        qrel = {int(k): int(v) for k, v in rec["qrel"].items()}

        # Split each chunk into sub-chunks using tokenizer length
        subchunks, subchunk_to_chunk = [], []
        for chunk_idx, chunk in enumerate(chunks):
            pieces = chunk_text(chunk, tokenizer, max_len=max_len, overlap=overlap)
            subchunks.extend(pieces)
            subchunk_to_chunk.extend([chunk_idx] * len(pieces))

        # Limit number of sub-chunks to candidate_chunk_depth × max_subchunks_per_chunk
        selected = []
        for i, sc in enumerate(subchunks):
            if len(selected) >= candidate_chunk_depth * max_subchunks_per_chunk:
                break
            selected.append((i, sc, subchunk_to_chunk[i]))

        results.append({
            "uuid": rec.get("uuid"),
            "query": query,
            "candidates": [sc for _, sc, _ in selected],
            "candidate_indices": [i for i, _, _ in selected],
            "original_chunk_indices": [cid for _, _, cid in selected],
            "qrel": qrel
        })

    print(f"Prepared {len(results)} queries for Stage 2 reranking directly from validation data")
    return results



# Now you can pass `stage2_ready_data` directly into rerank_candidates():
# reranked_results = rerank_candidates(stage2_ready_data, cross_model, k=5, batch_size=32)

'''
# ---------- Query-Aware Sub-chunk Splitter ----------
def chunk_text_capped(
    text,
    tokenizer,
    label=None,
    query=None,
    max_total_len=450,
    overlap=50,
    limit_chunks: bool = True
):
    """Split long text into sub-chunks that fit the token budget with query context."""
    query_len = len(tokenizer.encode(query, add_special_tokens=False)) if query else 30
    reserved = query_len + 3
    max_len = max_total_len - reserved
    if max_len <= 0:
        raise ValueError(f"Query too long: {query_len} tokens (max_total_len={max_total_len})")

    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) <= max_len:
        return [tokenizer.decode(tokens, skip_special_tokens=True)]

    max_chunks = {2: 2, 1: 4, 0: 5}.get(label, 3) if limit_chunks else float("inf")
    chunks, start = [], 0
    while start < len(tokens) and len(chunks) < max_chunks:
        end = min(start + max_len, len(tokens))
        chunk_tokens = tokens[start:end]
        chunks.append(tokenizer.decode(chunk_tokens, skip_special_tokens=True))
        if end == len(tokens):
            break
        start = end - overlap
    return chunks


def prepare_stage2_input_from_val(
    records,
    tokenizer_name: str = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
    max_subchunks_per_chunk: int = 2,
    candidate_chunk_depth: int = 100
):
    """Build Stage-2 reranker input from validation data (no chunk limit)."""
    from transformers import AutoTokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    except OSError:
        print(f"Warning: Could not load tokenizer '{tokenizer_name}', using fallback.")
        tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    results = []
    for rec in tqdm(records, desc="Preparing Stage 2 input from validation"):
        query = extract_question(rec["messages"][0]["content"])
        chunks = extract_chunks_as_strings(rec["messages"][0]["content"])
        qrel = {int(k): int(v) for k, v in rec["qrel"].items()}

        subchunks, subchunk_to_chunk = [], []
        for chunk_idx, chunk in enumerate(chunks):
            pieces = chunk_text_capped(
                text=chunk,
                tokenizer=tokenizer,
                label=0,
                query=query,
                limit_chunks=False
            )
            subchunks.extend(pieces)
            subchunk_to_chunk.extend([chunk_idx] * len(pieces))

        selected = [(i, sc, subchunk_to_chunk[i]) for i, sc in enumerate(subchunks)]
        results.append({
            "uuid": rec.get("uuid"),
            "query": query,
            "candidates": [sc for _, sc, _ in selected],
            "candidate_indices": [i for i, _, _ in selected],
            "original_chunk_indices": [cid for _, _, cid in selected],
            "qrel": qrel
        })

    print(f"Prepared {len(results)} validation queries.")
    return results

'''
# ------------------ Stage 1 Metrics ------------------

def compute_metrics_from_stage1(results, k=40, eval_threshold=1):
    maps, reciprocal_ranks, ndcgs = [], [], []
    acc_hits = 0

    for rec in results:
        ranked_indices = rec["candidate_indices"][:k]
        qrel = {int(k): int(v) for k, v in rec["qrel"].items()}
        relevant_docs = {i for i, v in qrel.items() if v >= eval_threshold}

        if ranked_indices and ranked_indices[0] in relevant_docs:
            acc_hits += 1

        # MAP
        hits, precisions = 0, []
        for rank_pos, idx in enumerate(ranked_indices, start=1):
            if idx in relevant_docs:
                hits += 1
                precisions.append(hits / rank_pos)
        ap = (sum(precisions) / len(relevant_docs)) if precisions else 0.0
        maps.append(ap)

        # MRR
        rr = 0.0
        for rank_pos, idx in enumerate(ranked_indices, start=1):
            if idx in relevant_docs:
                rr = 1.0 / rank_pos
                break
        reciprocal_ranks.append(rr)

        # nDCG
        dcg = sum((2 ** qrel.get(idx, 0) - 1) / log2(rank_pos + 1)
                  for rank_pos, idx in enumerate(ranked_indices, start=1))
        ideal_rels = sorted(qrel.values(), reverse=True)[:k]
        idcg = sum((2 ** rel - 1) / log2(i + 2) for i, rel in enumerate(ideal_rels))
        ndcg = dcg / idcg if idcg > 0 else 0.0
        ndcgs.append(ndcg)

    n = max(len(maps), 1)
    return sum(maps)/n, acc_hits/n, sum(reciprocal_ranks)/n, sum(ndcgs)/n

# ------------------ Stage 2 Metrics ------------------
# use qrel>0 as kabek version
def compute_metrics_from_reranked(results, k=40, eval_threshold=1):
    maps, reciprocal_ranks, ndcgs = [], [], []
    acc_hits = 0

    for rec in results:
        ranked_indices = rec["reranked_chunk_order"]
        qrel = {int(k): int(v) for k, v in rec["qrel"].items()}
        relevant_docs = {i for i, v in qrel.items() if v >= eval_threshold}

        if ranked_indices and ranked_indices[0] in relevant_docs:
            acc_hits += 1

        # MAP
        hits, precisions = 0, []
        for rank_pos, idx in enumerate(ranked_indices[:k], start=1):
            if idx in relevant_docs:
                hits += 1
                precisions.append(hits / rank_pos)
        ap = (sum(precisions) / len(relevant_docs)) if precisions else 0.0
        maps.append(ap)

        # MRR
        rr = 0.0
        for rank_pos, idx in enumerate(ranked_indices[:k], start=1):
            if idx in relevant_docs:
                rr = 1.0 / rank_pos
                break
        reciprocal_ranks.append(rr)

        # nDCG
        dcg = sum((2 ** qrel.get(idx, 0) - 1) / log2(rank_pos + 1)
                  for rank_pos, idx in enumerate(ranked_indices[:k], start=1))
        ideal_rels = sorted(qrel.values(), reverse=True)[:k]
        idcg = sum((2 ** rel - 1) / log2(i + 2) for i, rel in enumerate(ideal_rels))
        ndcg = dcg / idcg if idcg > 0 else 0.0
        ndcgs.append(ndcg)

    n = max(len(maps), 1)
    return sum(maps)/n, acc_hits/n, sum(reciprocal_ranks)/n, sum(ndcgs)/n

'''
# use max label version
def compute_metrics_from_reranked(results, k=40):
    """
    Compute MAP, Accuracy@1, MRR, and nDCG for reranked results.
    Relevance is defined as chunks with the highest label for that query.
    """
    maps, reciprocal_ranks, ndcgs = [], [], []
    acc_hits = 0

    for rec in results:
        ranked_indices = rec["reranked_chunk_order"]
        qrel = {int(idx): int(label) for idx, label in rec["qrel"].items()}

        # Determine highest label present in qrel
        max_label = max(qrel.values()) if qrel else 0
        relevant_docs = {i for i, v in qrel.items() if v == max_label}

        # Accuracy@1
        if ranked_indices and ranked_indices[0] in relevant_docs:
            acc_hits += 1

        # MAP
        hits, precisions = 0, []
        for rank_pos, idx in enumerate(ranked_indices[:k], start=1):
            if idx in relevant_docs:
                hits += 1
                precisions.append(hits / rank_pos)
        ap = (sum(precisions) / len(relevant_docs)) if relevant_docs else 0.0
        maps.append(ap)

        # MRR
        rr = 0.0
        for rank_pos, idx in enumerate(ranked_indices[:k], start=1):
            if idx in relevant_docs:
                rr = 1.0 / rank_pos
                break
        reciprocal_ranks.append(rr)

        # nDCG
        dcg = sum((2 ** qrel.get(idx, 0) - 1) / log2(rank_pos + 1)
                  for rank_pos, idx in enumerate(ranked_indices[:k], start=1))
        ideal_rels = sorted(qrel.values(), reverse=True)[:k]
        idcg = sum((2 ** rel - 1) / log2(i + 2) for i, rel in enumerate(ideal_rels))
        ndcg = dcg / idcg if idcg > 0 else 0.0
        ndcgs.append(ndcg)

    n = max(len(maps), 1)
    return sum(maps)/n, acc_hits/n, sum(reciprocal_ranks)/n, sum(ndcgs)/n

'''

'''

# ------------------ Stage 1: Retriever (DENSE ONLY - FAST) ------------------
def run_hybrid_retriever(
    data,
    dense_model,
    rrf_k=60,
    cand_per_system=None,
    batch_size=32,
    candidate_chunk_depth=80,
    max_subchunks_per_chunk=5,
    device="cpu",
    max_len=400,
    overlap=80
):
    tokenizer = AutoTokenizer.from_pretrained(dense_model[0].auto_model.config._name_or_path)
    results, recall_scores = [], []
    
    for ex in tqdm(data, desc="Stage 1: Hybrid Retrieval"):
        query = extract_question(ex["messages"][0]["content"])
        chunks = extract_chunks_as_strings(ex["messages"][0]["content"])
        qrel = {int(k): int(v) for k, v in ex["qrel"].items()}
        if not query or not chunks:
            continue
        
        # Sub-chunking
        subchunks, subchunk_to_chunk = [], []
        for chunk_idx, chunk in enumerate(chunks):
            pieces = chunk_text(chunk, tokenizer, max_len=max_len, overlap=overlap)
            subchunks.extend(pieces)
            subchunk_to_chunk.extend([chunk_idx] * len(pieces))
        if not subchunks:
            continue
        
        # Dense encoding only (skip BM25)
        embs = dense_model.encode([query] + subchunks, convert_to_tensor=True, batch_size=batch_size, device=device)
        q_emb, subchunk_embs = embs[0], embs[1:]
        dense_scores_all = util.cos_sim(q_emb, subchunk_embs)[0].cpu().numpy()
        
        # Candidate pre-filter (skip BM25, use only dense scores)
        if cand_per_system:
            dense_top = np.argsort(-dense_scores_all)[:cand_per_system]
            keep = dense_top
        else:
            keep = np.arange(len(subchunks))
        
        # Rank by dense scores only
        dense_rank = scores_to_ranks_desc(dense_scores_all[keep])
        ranked_sub_all = sorted(
            zip(keep, dense_scores_all[keep]), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        # Collapse to original chunks
        chunk_scores = defaultdict(float)
        for sub_idx, score in ranked_sub_all:
            chunk_id = subchunk_to_chunk[sub_idx]
            if score > chunk_scores[chunk_id]:
                chunk_scores[chunk_id] = score
        
        # Top-N chunks
        top_chunks = sorted(chunk_scores.items(), key=lambda x: x[1], reverse=True)[:candidate_chunk_depth]
        top_chunk_ids = {chunk_id for chunk_id, _ in top_chunks}
        
        # Select sub-chunks per top chunk
        selected_subchunks = []
        seen_counts = defaultdict(int)
        for sub_idx, score in ranked_sub_all:
            chunk_id = subchunk_to_chunk[sub_idx]
            if chunk_id in top_chunk_ids and seen_counts[chunk_id] < max_subchunks_per_chunk:
                selected_subchunks.append((sub_idx, score))
                seen_counts[chunk_id] += 1
        
        # Recall at chunk level
        relevant = get_relevant_from_qrel(qrel)
        r_all = recall_at_k(top_chunks, relevant, candidate_chunk_depth)
        if r_all is not None:
            recall_scores.append(r_all)
        
        # Output results for reranker
        results.append({
            "uuid": ex.get("uuid"),
            "query": query,
            "candidates": [subchunks[sub_idx] for sub_idx, _ in selected_subchunks],
            "candidate_indices": [sub_idx for sub_idx, _ in selected_subchunks],
            "original_chunk_indices": [subchunk_to_chunk[sub_idx] for sub_idx, _ in selected_subchunks],
            "qrel": qrel
        })
    
    avg_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
    print(f"[Stage 1] Recall@{candidate_chunk_depth} (chunk-level): {avg_recall:.2%}")
    return results


'''

# ------------------ Stage 1: Retriever ------------------

def run_hybrid_retriever(
    data,
    dense_model,
    rrf_k=60,
    cand_per_system=None,
    batch_size=32,
    candidate_chunk_depth=80,
    max_subchunks_per_chunk=5,
    device="cpu",
    max_len=400,
    overlap=80
):
    tokenizer = AutoTokenizer.from_pretrained(dense_model[0].auto_model.config._name_or_path)
    results, recall_scores = [], []

    for ex in tqdm(data, desc="Stage 1: Hybrid Retrieval"):
        query = extract_question(ex["messages"][0]["content"])
        chunks = extract_chunks_as_strings(ex["messages"][0]["content"])
        qrel = {int(k): int(v) for k, v in ex["qrel"].items()}
        if not query or not chunks:
            continue

        # Sub-chunking
        subchunks, subchunk_to_chunk = [], []
        for chunk_idx, chunk in enumerate(chunks):
            pieces = chunk_text(chunk, tokenizer, max_len=max_len, overlap=overlap)
            subchunks.extend(pieces)
            subchunk_to_chunk.extend([chunk_idx] * len(pieces))

        if not subchunks:
            continue

        # Dense encoding
        embs = dense_model.encode([query] + subchunks, convert_to_tensor=True, batch_size=batch_size, device=device)
        q_emb, subchunk_embs = embs[0], embs[1:]
        dense_scores_all = util.cos_sim(q_emb, subchunk_embs)[0].cpu().numpy()

        # BM25 scoring
        tokenized_subchunks = [sc.split() for sc in subchunks]
        bm25 = BM25L(tokenized_subchunks, k1=1.2, b=0.9, delta=0.5)
        bm25_scores_all = bm25.get_scores(query.split())

        # Candidate pre-filter
        if cand_per_system:
            dense_top = np.argsort(-dense_scores_all)[:cand_per_system]
            bm25_top = np.argsort(-bm25_scores_all)[:cand_per_system]
            keep = np.unique(np.concatenate([dense_top, bm25_top]))
        else:
            keep = np.arange(len(subchunks))

        dense_rank = scores_to_ranks_desc(dense_scores_all[keep])
        bm25_rank = scores_to_ranks_desc(bm25_scores_all[keep])
        fused_scores_sub = 1.0 / (rrf_k + dense_rank) + 1.0 / (rrf_k + bm25_rank)
        ranked_sub_all = sorted(zip(keep, fused_scores_sub), key=lambda x: x[1], reverse=True)

        # Collapse to original chunks
        chunk_scores = defaultdict(float)
        for sub_idx, score in ranked_sub_all:
            chunk_id = subchunk_to_chunk[sub_idx]
            if score > chunk_scores[chunk_id]:
                chunk_scores[chunk_id] = score

        # Top-N chunks
        top_chunks = sorted(chunk_scores.items(), key=lambda x: x[1], reverse=True)[:candidate_chunk_depth]
        top_chunk_ids = {chunk_id for chunk_id, _ in top_chunks}

        # Select sub-chunks per top chunk
        selected_subchunks = []
        seen_counts = defaultdict(int)
        for sub_idx, score in ranked_sub_all:
            chunk_id = subchunk_to_chunk[sub_idx]
            if chunk_id in top_chunk_ids and seen_counts[chunk_id] < max_subchunks_per_chunk:
                selected_subchunks.append((sub_idx, score))
                seen_counts[chunk_id] += 1

        # Recall at chunk level
        relevant = get_relevant_from_qrel(qrel)
        r_all = recall_at_k(top_chunks, relevant, candidate_chunk_depth)
        if r_all is not None:
            recall_scores.append(r_all)

        # Output results for reranker
        results.append({
            "uuid": ex.get("uuid"),
            "query": query,
            "candidates": [subchunks[sub_idx] for sub_idx, _ in selected_subchunks],
            "candidate_indices": [sub_idx for sub_idx, _ in selected_subchunks],
            "original_chunk_indices": [subchunk_to_chunk[sub_idx] for sub_idx, _ in selected_subchunks],
            "qrel": qrel
        })

    avg_recall = sum(recall_scores) / len(recall_scores)
    print(f"[Stage 1] Recall@{candidate_chunk_depth} (chunk-level): {avg_recall:.2%}")
    return results



# ------------------ Stage 2: Reranker ------------------

def rerank_candidates(retrieval_results, cross_model, k=5, batch_size=32):
    reranked_results = []
    recall_scores = []

    for ex in tqdm(retrieval_results, desc="Stage 2: Cross-Encoder Reranking"):
        query = ex["query"]
        subchunks = ex["candidates"]
        subchunk_ids = ex["candidate_indices"]
        chunk_indices = ex["original_chunk_indices"]
        qrel = ex["qrel"]

        # Cross-encoder scoring
        pairs = [(query, sc) for sc in subchunks]
        scores = cross_model.predict(pairs, batch_size=batch_size)

        # Rank subchunks 
        ranked_subchunks = sorted(
            zip(subchunk_ids, subchunks, scores, chunk_indices),
            key=lambda x: -float(x[2])
        )

        # Collapse to chunks
        chunk_scores = defaultdict(float)
        for _, _, score, chunk_id in ranked_subchunks:
            if score > chunk_scores[chunk_id]:
                chunk_scores[chunk_id] = float(score)

        ranked_chunks = sorted(chunk_scores.items(), key=lambda x: x[1], reverse=True)

        # Recall at chunk level
        relevant = get_relevant_from_qrel(qrel)
        r_all = recall_at_k(ranked_chunks, relevant, k)
        if r_all is not None:
            recall_scores.append(r_all)

        # Store results
        reranked_results.append({
            "uuid": ex["uuid"],
            "query": query,
            "reranked_chunk_order": [cid for cid, _ in ranked_chunks[:k]],
            # "reranked_subchunk_order": [sid for sid, _, _, _ in ranked_subchunks[:k]],  # optional debugging key
            "qrel": qrel
        })

    avg_recall = sum(recall_scores) / len(recall_scores)
    print(f"[Stage 2] Recall@{k} (chunk-level): {avg_recall:.2%}")
    return reranked_results


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cross_model = CrossEncoder(args.reranker_model, device=device)

    # ---------- Stage 1 ----------
    if args.skip_stage1:
        print(f"Loading precomputed Stage 1 results from: {args.stage1_output}")
        with open(args.stage1_output, "r") as f:
            retrieval_results = [json.loads(line) for line in f]

    elif args.prepare_stage2_from_val:
        print("Building Stage 2 input directly from validation data (skipping retriever)...")
        with open(args.data, "r") as f:
            chunk_val = [json.loads(line) for line in f]

        retrieval_results = prepare_stage2_input_from_val(
            chunk_val,
            tokenizer_name=args.retriever_model)

    else:
        print("Running Stage 1 retrieval...")
        with open(args.data, "r") as f:
            chunk_val = [json.loads(line) for line in f]

        retrieval_results = run_hybrid_retriever(
            chunk_val,
            dense_model=SentenceTransformer(args.retriever_model, device=device),
            rrf_k=args.rrf_k,
            cand_per_system=args.cand_per_system,
            candidate_chunk_depth=args.candidate_chunk_depth,
            max_subchunks_per_chunk=args.max_subchunks_per_chunk,
            device=device,
            max_len=args.max_len,
            overlap=args.overlap
        )

        print(f"Saving Stage 1 results to {args.stage1_output} ...")
        with open(args.stage1_output, "w") as f:
            for rec in retrieval_results:
                f.write(json.dumps(rec, default=lambda o: int(o) if isinstance(o, np.integer) else o) + "\n")

    # ---------- Stage 2 ----------
    print("Running Stage 2 reranking...")
    reranked_results = rerank_candidates(
        retrieval_results, cross_model, k=args.k, batch_size=args.batch_size
    )

    mapk, acc1, mrrk, ndcgk = compute_metrics_from_reranked(reranked_results, k=args.k)
    print(
        f"\nFinal Reranker Metrics:\n"
        f"MAP@{args.k}:  {mapk:.4f}\n"
        f"Acc@1:         {acc1:.4f}\n"
        f"MRR@{args.k}:  {mrrk:.4f}\n"
        f"nDCG@{args.k}: {ndcgk:.4f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Two-Stage Chunk Reranking Pipeline")
    add = parser.add_argument

    # I/O & models
    add("--data", type=str, required=True, help="Input JSONL file (validation or test set)")
    add("--retriever_model", type=str, default="multi-qa-MiniLM-L6-cos-v1", help="Bi-encoder model for dense retrieval")
    add("--reranker_model", type=str, default="finetuned_cross_encoder", help="Cross-encoder reranker model path")

    # Retrieval config
    add("--k", type=int, default=5, help="Top-k cutoff for evaluation")
    add("--candidate_chunk_depth", type=int, default=120, help="Top-N original chunks kept from retrieval")
    add("--cand_per_system", type=int, default=None, help="Top-N candidates from each retriever (BM25 and dense)")
    add("--rrf_k", type=int, default=60, help="RRF fusion constant")

    # Chunking config
    add("--max_subchunks_per_chunk", type=int, default=5, help="Max subchunks per original chunk")
    add("--max_len", type=int, default=400, help="Max token length per subchunk")
    add("--overlap", type=int, default=80, help="Subchunk overlap (token count)")

    # Runtime
    add("--batch_size", type=int, default=32, help="Batch size for reranking")

    # Control flow
    add("--stage1_output", type=str, default="stage1_results.jsonl", help="Save or load Stage 1 results")
    add("--skip_stage1", action="store_true", help="Skip retrieval and load results from --stage1_output")
    add("--prepare_stage2_from_val", action="store_true", help="Build Stage 2 input directly from validation JSONL (bypass retriever)")

    main(parser.parse_args())


