import os, json, random, itertools, math
from tqdm import tqdm
import re
import json

from transformers import AutoTokenizer

from sentence_transformers import SentenceTransformer, util
import torch
import pdb
from rank_bm25 import BM25L

import numpy as np

SEED        = 42

def set_seed(seed: int = SEED):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_jsonl(path: str):
    """
    Load a JSONL file (UTF-8 encoded) into a list of dicts.
    Each line should be a valid JSON object.
    """
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# Specific patterns first, generic last
_FINANCE_PATTERN = re.compile(r"""
    \$\d{1,3}(?:,\d{3})*(?:\.\d+)?         # $1,000.50
  | \d+(?:\.\d+)?%                         # 12.4%
  | (?<![A-Za-z0-9])([A-Z]{1,5})(?![A-Za-z0-9])  # Tickers: AAPL, TSLA (whole token)
  | \b\d{1,2}-[A-Za-z]+\b                  # SEC forms: 10-K, 8-K, 20-F, S-1, etc.
  | [A-Za-z0-9_]+(?:-[A-Za-z0-9_]+)*       # Words (keep hyphenated compounds)
""", re.VERBOSE)

_TICKER_FULL = re.compile(r"^[A-Z]{1,5}$")

def finance_tokenizer(text: str):
    raw = _FINANCE_PATTERN.findall(text)
    tokens = []
    for tok in raw:
        # handle optional capture group (tickers)
        if isinstance(tok, tuple):
            tok = next(t for t in tok if t)
        # preserve uppercase tickers; lowercase everything else
        tokens.append(tok if _TICKER_FULL.fullmatch(tok) else tok.lower())
    return tokens


## extract questions from message content
def extract_question(content: str) -> str:
    # normalize newlines
    text = content.strip()
    
    # look for the main pattern: between "Question:" and "Text chunks:"
    match = re.search(r"Question:\s*(.*?)\s*Text chunks:", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    
    # fallback: take the last "Question:" if multiple exist
    all_matches = re.findall(r"Question:\s*(.*)", text)
    if all_matches:
        return all_matches[-1].strip()
    


# exctract chunks from per messeage as list
def extract_chunks_as_strings(content: str):
    # split after "Text chunks:"
    parts = content.split("Text chunks:", 1)
    if len(parts) < 2:
        return []

    chunks_text = parts[1].strip()

    # regex to capture index + text
    pattern = re.compile(r"\[Chunk Index (\d+)\]\s*(.*?)(?=\[Chunk Index \d+\]|\Z)", re.DOTALL)
    chunks = []
    for match in pattern.finditer(chunks_text):
        chunks.append(match.group(2).strip())  # only keep text, ignore index

    return chunks



def get_relevant_from_qrel(qrel: dict, top_only=False):
    """
    Extract relevant chunk indices from qrel.
    If top_only=True, only keep the highest graded relevance (e.g., 2).
    """
    if top_only:
        max_label = max(qrel.values())
        return {int(i) for i, v in qrel.items() if v == max_label}
    else:
        return {int(i) for i, v in qrel.items() if v > 0}



def recall_at_k(ranked, relevant_set, k=10):
    """
    ranked: list of (idx, score) from retriever
    relevant_set: set of relevant indices from qrel
    """
    retrieved = {idx for idx, _ in ranked[:k]}
    if not relevant_set:
        return 0.0
    return len(retrieved & relevant_set) / len(relevant_set)




# helper: split text into <= max_len tokens with overlap
def chunk_text(text, tokenizer, max_len=400, overlap=80):
    tokens = tokenizer.encode(text, add_special_tokens=False)
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + max_len, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text = tokenizer.decode(chunk_tokens,skip_special_tokens=True)
        chunks.append(chunk_text)
        if end == len(tokens):
            break
        start = end - overlap
    return chunks



def evaluate_retriever(
    data,
    model,
    k=20,
    batch_size=128,
    jsonl_path="retriever_results.jsonl",
    summary_path="retriever_summary.json"
):
    recall_all_scores = []
    recall_top_scores = []

    device = model.device if hasattr(model, "device") else "cpu"

    hf_model_name = model[0].auto_model.config._name_or_path
    tokenizer = AutoTokenizer.from_pretrained(hf_model_name)

    with open(jsonl_path, "w", encoding="utf-8") as fout:
        for i, ex in enumerate(tqdm(data, desc="Evaluating retriever", unit="example")):
            content = ex["messages"][0]["content"]
            qrel = ex["qrel"]

            query = extract_question(content)
            docs = extract_chunks_as_strings(content)

            if not query or not docs:
                continue

            # apply token-safe chunking to each doc
            safe_docs = []
            doc_map = []  # map sub-chunks back to parent doc idx
            for doc_idx, doc in enumerate(docs):
                sub_chunks = chunk_text(doc, tokenizer, max_len=512, overlap=50)
                safe_docs.extend(sub_chunks)
                doc_map.extend([doc_idx] * len(sub_chunks))

            # Encode query + safe chunks
            embeddings = model.encode(
                [query] + safe_docs,
                batch_size=batch_size,
                convert_to_tensor=True,
                show_progress_bar=False,
                device=device
            )
            q_emb = embeddings[0]
            doc_emb = embeddings[1:]

            # Rank all sub-chunks
            scores = util.cos_sim(q_emb, doc_emb)[0]
            ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)



            # Collapse sub-chunks back to parent doc level
            doc_scores = {}
            for sub_idx, score in ranked:
                parent_idx = doc_map[sub_idx]
                if parent_idx not in doc_scores:
                    doc_scores[parent_idx] = score
                else:
                    doc_scores[parent_idx] = max(doc_scores[parent_idx], score)

            ranked_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
       

            # Relevant indices
            all_relevant = get_relevant_from_qrel(qrel, top_only=False)
            top_relevant = get_relevant_from_qrel(qrel, top_only=True)

            # Recall@k (using parent doc indices)
            r_all = recall_at_k(ranked_docs, all_relevant, k)
            r_top = recall_at_k(ranked_docs, top_relevant, k)

            if r_all is not None:
                recall_all_scores.append(r_all)
            if r_top is not None:
                recall_top_scores.append(r_top)

            # Save record
            result_record = {
                "uuid": ex.get("uuid", f"ex_{i}"),
                "query": query,
                f"Recall@{k}_all": r_all,
                f"Recall@{k}_top": r_top,
                "n_docs": len(docs),
                "n_safe_chunks": len(safe_docs),
                "relevant_indices": sorted(list(all_relevant)),
                "top_relevant_indices": sorted(list(top_relevant)),
                "topk_ranked": [idx for idx, _ in ranked_docs[:k]]
            }
            fout.write(json.dumps(result_record) + "\n")

    # Aggregate
    avg_all = sum(recall_all_scores) / len(recall_all_scores) if recall_all_scores else 0
    avg_top = sum(recall_top_scores) / len(recall_top_scores) if recall_top_scores else 0

    summary = {
        f"Recall@{k}_all_avg": avg_all,
        f"Recall@{k}_top_avg": avg_top,
        "N_eval": len(recall_all_scores)
    }

    with open(summary_path, "w", encoding="utf-8") as fsum:
        json.dump(summary, fsum, indent=2)

    return summary





def evaluate_hybrid_retriever(
    data,
    dense_model,
    k=20,
    alpha=0.5,  # NEW: weight for dense vs BM25
    batch_size=128,
    jsonl_path="hybrid_retriever_results.jsonl",
    summary_path="hybrid_retriever_summary.json"
):
    """
    Evaluate hybrid retriever (Dense + BM25)
    
    Args:
        alpha: Weight for dense retrieval (0=BM25 only, 1=dense only, 0.5=equal)
    """
    recall_all_scores = []
    recall_top_scores = []
    device = dense_model.device if hasattr(dense_model, "device") else "cpu"
    hf_model_name = dense_model[0].auto_model.config._name_or_path
    tokenizer = AutoTokenizer.from_pretrained(hf_model_name)
    
    with open(jsonl_path, "w", encoding="utf-8") as fout:
        for i, ex in enumerate(tqdm(data, desc="Evaluating hybrid retriever", unit="example")):
            content = ex["messages"][0]["content"]
            qrel = ex["qrel"]
            query = extract_question(content)
            #query = "Represent this question for retrieving relevant documents: " + query
            docs = extract_chunks_as_strings(content)
            
            if not query or not docs:
                continue
            
            # Apply token-safe chunking to each doc
            safe_docs = []
            doc_map = []  # map sub-chunks back to parent doc idx
            for doc_idx, doc in enumerate(docs):
                sub_chunks = chunk_text(doc, tokenizer, max_len=512, overlap=50)
                safe_docs.extend(sub_chunks)
                doc_map.extend([doc_idx] * len(sub_chunks))
            
            # ============================================
            # DENSE RETRIEVAL (Your existing code)
            # ============================================
            embeddings = dense_model.encode(
                [query] + safe_docs,
                batch_size=batch_size,
                convert_to_tensor=True,
                show_progress_bar=False,
                device=device
            )
            q_emb = embeddings[0]
            doc_emb = embeddings[1:]
            
            # Dense scores
            dense_scores = util.cos_sim(q_emb, doc_emb)[0].cpu().numpy()
            
            # Normalize dense scores to [0, 1]
            if dense_scores.max() > dense_scores.min():
                dense_scores = (dense_scores - dense_scores.min()) / (dense_scores.max() - dense_scores.min())
            else:
                dense_scores = np.zeros_like(dense_scores)
            
            # ============================================
            # BM25 RETRIEVAL (NEW)
            # ============================================
            """
            # Tokenize for BM25
            tokenized_docs = [doc.lower().split() for doc in safe_docs]
            tokenized_query = query.lower().split()
            
            bm25 = BM25Okapi(tokenized_docs)
            bm25_scores = bm25.get_scores(tokenized_query)
            """

            
            tokenized_docs  = [finance_tokenizer(doc) for doc in safe_docs]
            tokenized_query = finance_tokenizer(query)
            
            bm25 = BM25L(tokenized_docs, k1=1.2, b=0.9, delta=0.5)  # good start for uneven lengths
            bm25_scores = bm25.get_scores(tokenized_query)

            
            # Normalize BM25 scores to [0, 1]
            if bm25_scores.max() > bm25_scores.min():
                bm25_scores = (bm25_scores - bm25_scores.min()) / (bm25_scores.max() - bm25_scores.min())
            else:
                bm25_scores = np.zeros_like(bm25_scores)
            
            # ============================================
            # HYBRID COMBINATION (NEW)
            # ============================================
            # Weighted combination
            hybrid_scores = alpha * dense_scores + (1 - alpha) * bm25_scores
            
            # Rank all sub-chunks by hybrid scores
            ranked = sorted(enumerate(hybrid_scores), key=lambda x: x[1], reverse=True)
            
            # ============================================
            # COLLAPSE TO PARENT DOCS (Your existing logic)
            # ============================================
            doc_scores = {}
            for sub_idx, score in ranked:
                parent_idx = doc_map[sub_idx]
                if parent_idx not in doc_scores:
                    doc_scores[parent_idx] = score
                else:
                    doc_scores[parent_idx] = max(doc_scores[parent_idx], score)
            
            ranked_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
            
            # Relevant indices
            all_relevant = get_relevant_from_qrel(qrel, top_only=False)
            top_relevant = get_relevant_from_qrel(qrel, top_only=True)
            
            # Recall@k
            r_all = recall_at_k(ranked_docs, all_relevant, k)
            r_top = recall_at_k(ranked_docs, top_relevant, k)
            
            if r_all is not None:
                recall_all_scores.append(r_all)
            if r_top is not None:
                recall_top_scores.append(r_top)
            
            # Save record with additional hybrid info
            result_record = {
                "uuid": ex.get("uuid", f"ex_{i}"),
                "query": query,
                f"Recall@{k}_all": r_all,
                f"Recall@{k}_top": r_top,
                "alpha": alpha,  # NEW: track alpha used
                "n_docs": len(docs),
                "n_safe_chunks": len(safe_docs),
                "relevant_indices": sorted(list(all_relevant)),
                "top_relevant_indices": sorted(list(top_relevant)),
                "topk_ranked": [idx for idx, _ in ranked_docs[:k]]
            }
            fout.write(json.dumps(result_record) + "\n")
    
    # Aggregate
    avg_all = sum(recall_all_scores) / len(recall_all_scores) if recall_all_scores else 0
    avg_top = sum(recall_top_scores) / len(recall_top_scores) if recall_top_scores else 0
    
    summary = {
        "retrieval_method": "hybrid",
        "alpha": alpha,
        f"Recall@{k}_all_avg": avg_all,
        f"Recall@{k}_top_avg": avg_top,
        "N_eval": len(recall_all_scores)
    }
    
    with open(summary_path, "w", encoding="utf-8") as fsum:
        json.dump(summary, fsum, indent=2)
    
    print(f"\n{'='*50}")
    print(f"Hybrid Retrieval Results (alpha={alpha})")
    print(f"{'='*50}")
    print(f"Recall@{k} (all relevant): {avg_all:.2%}")
    print(f"Recall@{k} (top relevant): {avg_top:.2%}")
    print(f"Evaluated on {len(recall_all_scores)} examples")
    print(f"{'='*50}\n")
    
    return summary



def scores_to_ranks_desc(scores: np.ndarray) -> np.ndarray:
    """
    Convert scores to 1-based ranks in descending order (higher score = better rank).
    Handles NaNs by treating them as -inf (worst).
    Ties get the same rank as their first occurrence (stable ranking by order).
    """
    if scores.ndim != 1:
        scores = scores.ravel()

    # Treat NaNs as -inf so they go to the bottom
    scores = np.where(np.isnan(scores), -np.inf, scores)

    order = np.argsort(-scores, kind="mergesort")  # stable sort
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, scores.shape[0] + 1, dtype=np.int32)
    return ranks
'''

def evaluate_hybrid_retriever_rrf(
    data,
    dense_model,
    k=20,
    rrf_k=60,                 # NEW: RRF constant (default 60)
    batch_size=128,
    jsonl_path="hybrid_rrf_results.jsonl",
    summary_path="hybrid_rrf_summary.json"
):
    
    Evaluate hybrid retriever (Dense + BM25) using Reciprocal Rank Fusion (RRF).
    
    RRF(d) = sum_m 1 / (rrf_k + rank_m(d))
      - We compute ranks at the sub-chunk level for both BM25 and Dense,
        fuse via RRF, then collapse to parent docs by taking max RRF score.
    """
    recall_all_scores = []
    recall_top_scores = []

    device = getattr(dense_model, "device", "cpu")
    hf_model_name = dense_model[0].auto_model.config._name_or_path
    tokenizer = AutoTokenizer.from_pretrained(hf_model_name)

    with open(jsonl_path, "w", encoding="utf-8") as fout:
        for i, ex in enumerate(tqdm(data, desc="Evaluating RRF hybrid retriever", unit="example")):
            content = ex["messages"][0]["content"]
            qrel = ex["qrel"]
            query = extract_question(content)
            docs = extract_chunks_as_strings(content)

            if not query or not docs:
                continue

            # -------------------------------
            # Token-safe sub-chunking
            # -------------------------------
            safe_docs = []
            doc_map = []  # map sub-chunk -> parent doc idx
            for doc_idx, doc in enumerate(docs):
                sub_chunks = chunk_text(doc, tokenizer, max_len=512, overlap=50)
                safe_docs.extend(sub_chunks)
                doc_map.extend([doc_idx] * len(sub_chunks))

            if len(safe_docs) == 0:
                continue

            # -------------------------------
            # DENSE RETRIEVAL (scores)
            # -------------------------------
            embeddings = dense_model.encode(
                [query] + safe_docs,
                batch_size=batch_size,
                convert_to_tensor=True,
                show_progress_bar=False,
                device=device
            )
            q_emb = embeddings[0]
            doc_emb = embeddings[1:]
            dense_scores = util.cos_sim(q_emb, doc_emb)[0].cpu().numpy()  # shape: [num_subchunks]

            
            # Tokenize
            tokenized_docs  = [finance_tokenizer(doc) for doc in safe_docs]
            tokenized_query = finance_tokenizer(query)
            
            # Try a solid starting point
            bm25 = BM25L(tokenized_docs, k1=1.2, b=0.9, delta=0.5)
            bm25_scores = bm25.get_scores(tokenized_query)




            dense_rank = scores_to_ranks_desc(dense_scores)
            bm25_rank = scores_to_ranks_desc(bm25_scores)

            # -------------------------------
            # RRF at sub-chunk level
            # -------------------------------
            rrf_scores_sub = 1.0 / (rrf_k + dense_rank) + 1.0 / (rrf_k + bm25_rank)

            # Rank sub-chunks by RRF
            ranked_sub = sorted(enumerate(rrf_scores_sub), key=lambda x: x[1], reverse=True)

            # -------------------------------
            # Collapse to parent docs (max RRF over its sub-chunks)
            # -------------------------------
            doc_scores = {}
            for sub_idx, score in ranked_sub:
                parent_idx = doc_map[sub_idx]
                if parent_idx not in doc_scores:
                    doc_scores[parent_idx] = score
                else:
                    if score > doc_scores[parent_idx]:
                        doc_scores[parent_idx] = score

            ranked_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)

            # -------------------------------
            # Compute Recall@k
            # -------------------------------
            all_relevant = get_relevant_from_qrel(qrel, top_only=False)
            top_relevant = get_relevant_from_qrel(qrel, top_only=True)

            r_all = recall_at_k(ranked_docs, all_relevant, k)
            r_top = recall_at_k(ranked_docs, top_relevant, k)

            if r_all is not None:
                recall_all_scores.append(r_all)
            if r_top is not None:
                recall_top_scores.append(r_top)

            # Save per-example record
            result_record = {
                "uuid": ex.get("uuid", f"ex_{i}"),
                "query": query,
                f"Recall@{k}_all": r_all,
                f"Recall@{k}_top": r_top,
                "fusion": "RRF",
                "rrf_k": rrf_k,
                "n_docs": len(docs),
                "n_safe_chunks": len(safe_docs),
                "relevant_indices": sorted(list(all_relevant)),
                "top_relevant_indices": sorted(list(top_relevant)),
                "topk_ranked": [idx for idx, _ in ranked_docs[:k]]
            }
            fout.write(json.dumps(result_record) + "\n")

    # -------------------------------
    # Aggregate & summarize
    # -------------------------------
    avg_all = (sum(recall_all_scores) / len(recall_all_scores)) if recall_all_scores else 0.0
    avg_top = (sum(recall_top_scores) / len(recall_top_scores)) if recall_top_scores else 0.0
    summary = {
        "retrieval_method": "hybrid_rrf",
        "rrf_k": rrf_k,
        f"Recall@{k}_all_avg": avg_all,
        f"Recall@{k}_top_avg": avg_top,
        "N_eval": len(recall_all_scores),
    }

    with open(summary_path, "w", encoding="utf-8") as fsum:
        json.dump(summary, fsum, indent=2)

    print("\n" + "=" * 50)
    print(f"Hybrid Retrieval Results (RRF, rrf_k={rrf_k})")
    print("=" * 50)
    print(f"Recall@{k} (all relevant): {avg_all:.2%}")
    print(f"Recall@{k} (top relevant): {avg_top:.2%}")
    print(f"Evaluated on {len(recall_all_scores)} examples")
    print("=" * 50 + "\n")

    return summary
'''

def evaluate_hybrid_retriever_rrf(
    data,
    dense_model,
    k=20,
    rrf_k=60,                 # RRF constant
    batch_size=128,
    jsonl_path="hybrid_rrf_results.jsonl",
    summary_path="hybrid_rrf_summary.json",
    cand_per_system: int | None = None,   # NEW: candidate depth per retriever
):
    """
    Evaluate hybrid retriever (Dense + BM25L) using Reciprocal Rank Fusion (RRF).

    If cand_per_system is None -> fuse ALL sub-chunks (original behavior).
    If cand_per_system is an int -> take top-N from each system, union, then fuse.
    """
    recall_all_scores, recall_top_scores = [], []

    device = getattr(dense_model, "device", "cpu")
    hf_model_name = dense_model[0].auto_model.config._name_or_path
    tokenizer = AutoTokenizer.from_pretrained(hf_model_name)

    with open(jsonl_path, "w", encoding="utf-8") as fout:
        for i, ex in enumerate(tqdm(data, desc="Evaluating RRF hybrid retriever", unit="example")):
            content = ex["messages"][0]["content"]
            qrel = ex["qrel"]
            query = extract_question(content)
            docs = extract_chunks_as_strings(content)
            if not query or not docs:
                continue

            # -------- sub-chunking --------
            safe_docs, doc_map = [], []
            for doc_idx, doc in enumerate(docs):
                sub_chunks = chunk_text(doc, tokenizer, max_len=512, overlap=50)
                safe_docs.extend(sub_chunks)
                doc_map.extend([doc_idx] * len(sub_chunks))
            if not safe_docs:
                continue

            # -------- dense scores --------
            embs = dense_model.encode(
                [query] + safe_docs,
                batch_size=batch_size,
                convert_to_tensor=True,
                show_progress_bar=False,
                device=device
            )
            q_emb, doc_emb = embs[0], embs[1:]
            dense_scores_all = util.cos_sim(q_emb, doc_emb)[0].cpu().numpy()  # (num_subchunks,)

            # -------- BM25L scores (with finance tokenizer) --------
            tokenized_docs  = [finance_tokenizer(doc) for doc in safe_docs]
            tokenized_query = finance_tokenizer(query)
            bm25 = BM25L(tokenized_docs, k1=1.2, b=0.9, delta=0.5)
            bm25_scores_all = bm25.get_scores(tokenized_query)               # (num_subchunks,)

            # -------- candidate pre-filter (optional) --------
            if cand_per_system is not None:
                dense_top = np.argsort(-dense_scores_all)[:cand_per_system]
                bm25_top  = np.argsort(-bm25_scores_all)[:cand_per_system]
                keep = np.unique(np.concatenate([dense_top, bm25_top]))
                # ranks computed within the kept pool
                dense_rank = scores_to_ranks_desc(dense_scores_all[keep])
                bm25_rank  = scores_to_ranks_desc(bm25_scores_all[keep])
                rrf_scores_sub = 1.0/(rrf_k + dense_rank) + 1.0/(rrf_k + bm25_rank)
                # pair kept indices with fused scores
                ranked_sub = sorted(zip(keep, rrf_scores_sub), key=lambda x: x[1], reverse=True)
            else:
                # original behavior: fuse over all sub-chunks
                dense_rank = scores_to_ranks_desc(dense_scores_all)
                bm25_rank  = scores_to_ranks_desc(bm25_scores_all)
                rrf_scores_sub = 1.0/(rrf_k + dense_rank) + 1.0/(rrf_k + bm25_rank)
                ranked_sub = sorted(enumerate(rrf_scores_sub), key=lambda x: x[1], reverse=True)

            # -------- collapse to parent docs (max) --------
            doc_scores = {}
            for sub_idx, score in ranked_sub:
                pid = doc_map[sub_idx]
                if (pid not in doc_scores) or (score > doc_scores[pid]):
                    doc_scores[pid] = score
            ranked_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)

            # -------- metrics --------
            all_relevant = get_relevant_from_qrel(qrel, top_only=False)
            top_relevant = get_relevant_from_qrel(qrel, top_only=True)
            r_all = recall_at_k(ranked_docs, all_relevant, k)
            r_top = recall_at_k(ranked_docs, top_relevant, k)
            if r_all is not None: recall_all_scores.append(r_all)
            if r_top is not None: recall_top_scores.append(r_top)

            # -------- log --------
            result_record = {
                "uuid": ex.get("uuid", f"ex_{i}"),
                "query": query,
                f"Recall@{k}_all": r_all,
                f"Recall@{k}_top": r_top,
                "fusion": "RRF",
                "rrf_k": rrf_k,
                "cand_per_system": cand_per_system,
                "n_docs": len(docs),
                "n_safe_chunks": len(safe_docs),
                "relevant_indices": sorted(list(all_relevant)),
                "top_relevant_indices": sorted(list(top_relevant)),
                "topk_ranked": [idx for idx, _ in ranked_docs[:k]]
            }
            fout.write(json.dumps(result_record) + "\n")

    # -------- aggregate --------
    avg_all = (sum(recall_all_scores) / len(recall_all_scores)) if recall_all_scores else 0.0
    avg_top = (sum(recall_top_scores) / len(recall_top_scores)) if recall_top_scores else 0.0
    summary = {
        "retrieval_method": "hybrid_rrf",
        "rrf_k": rrf_k,
        "cand_per_system": cand_per_system,
        f"Recall@{k}_all_avg": avg_all,
        f"Recall@{k}_top_avg": avg_top,
        "N_eval": len(recall_all_scores),
    }
    with open(summary_path, "w", encoding="utf-8") as fsum:
        json.dump(summary, fsum, indent=2)

    print("\n" + "=" * 50)
    print(f"Hybrid Retrieval Results (RRF, rrf_k={rrf_k}, cand={cand_per_system})")
    print("=" * 50)
    print(f"Recall@{k} (all relevant): {avg_all:.2%}")
    print(f"Recall@{k} (top relevant): {avg_top:.2%}")
    print(f"Evaluated on {len(recall_all_scores)} examples")
    print("=" * 50 + "\n")

    return summary

