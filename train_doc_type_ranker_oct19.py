# train_doc_type_ranker.py
# Two-stage fine-tuning for financial document-type ranking optimized for MAP@5.
# Stage 1: MultipleNegativesRankingLoss (positives: qrel > 1)
# Stage 2: MarginMSELoss (pairwise ordering using full 0–4 labels)
# Saves to: finetuned_doc_type_ranker/

import os, json, random, itertools, math
from typing import List, Dict, Any, Tuple
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, InputExample, losses, util

from math import log2
import pdb

from data_util import extract_question
# ---- Config ----
TRAIN_PATH = "document_ranking_train.jsonl"
VAL_PATH = "document_ranking_val.jsonl"
OUTPUT_DIR = "checkpoints/finetuned_doc_type_ranker_oct19"

SEED = 42
TRAIN_MAX_SEQ_LEN = 384
VAL_MAX_SEQ_LEN = 512
# Stage 1 (contrastive)
S1_EPOCHS = 2
S1_BATCH = 32
S1_LR = 5e-5
S1_WARMUP = 100

# Stage 2 (pairwise)
S2_EPOCHS = 5
S2_BATCH = 16
S2_LR = 2e-5
S2_WARMUP = 50

# Eval
MAP_AT_K = 5
POS_THRESHOLD = 2  # qrel > 1 => positives are 2,3,4
EVAL_THRESHOLD = 1  # qrel > 1 => positives are 2,3,4

# Doc-type texts must align with indices 0..4 used in your dataset
DOC_TYPE_TEXTS = [
    "DEF14A Proxy Statement: executive compensation, board governance, and shareholder proposals.",
    "10-K Annual Report: audited yearly SEC filing with comprehensive financials and risk factors.",
    "10-Q Quarterly Report: unaudited quarterly results, MD&A, and updated risk disclosures.",
    "8-K Current Report: ad-hoc disclosure of material events and earnings releases.",
    "Earnings Report: company-issued press release & earnings call highlights with KPIs and outlook."
]

def set_seed(seed: int = SEED):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    """Load JSONL format (one JSON object per line)"""
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def load_json(path: str) -> List[Dict[str, Any]]:
    """Load JSON format (array of objects or single object)"""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Handle both array and single object
    if isinstance(data, list):
        return data
    else:
        return [data]

# -------- Stage 1 dataset: (query, positive_type_text) pairs --------
def build_stage1_examples(records: List[Dict[str, Any]], pos_threshold: int = POS_THRESHOLD) -> List[InputExample]:
    examples: List[InputExample] = []
    for rec in records:
        q = extract_question(rec["messages"][0]["content"])  
        qrel = {int(k): int(v) for k, v in rec["qrel"].items()}
        pos_idxs = [i for i, v in qrel.items() if v >= pos_threshold]
        if not pos_idxs:
            # fallback to single best if no >= threshold
            best = max(qrel, key=qrel.get)
            pos_idxs = [int(best)]
        for i in pos_idxs:
            examples.append(InputExample(texts=[q, DOC_TYPE_TEXTS[i]]))
    return examples

# -------- Stage 2 dataset: (query, more_relevant, less_relevant, margin) triplets --------
def build_stage2_examples(records: List[Dict[str, Any]]) -> List[InputExample]:
    examples: List[InputExample] = []
    for rec in records:
        q = extract_question(rec["messages"][0]["content"])  
        qrel = {int(k): int(v) for k, v in rec["qrel"].items()}
        items = list(qrel.items())  # (idx, score)
        # Add pairwise when s1 > s2
        for (i1, s1), (i2, s2) in itertools.permutations(items, 2):
            if s1 > s2:
                margin = float(s1 - s2)  # simple ordinal gap (1..4)
                examples.append(InputExample(texts=[q, DOC_TYPE_TEXTS[i1], DOC_TYPE_TEXTS[i2]], label=margin))
    return examples



def compute_metrics(model: SentenceTransformer, records: List[Dict[str, Any]], k: int = MAP_AT_K) -> Tuple[float, float, float, float]:
    if not records:
        return 0.0, 0.0, 0.0, 0.0
    device = model.device
    type_embs = model.encode(DOC_TYPE_TEXTS, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False, device=device)

    maps, reciprocal_ranks, ndcgs = [], [], []
    acc_hits = 0

    for rec in records:
        q = extract_question(rec["messages"][0]["content"])  
        qrel = {int(k): int(v) for k, v in rec["qrel"].items()}
        relevant = {i for i, v in qrel.items() if v >= EVAL_THRESHOLD}

        #  Skip queries with no relevant documents
        if len(relevant) == 0:
            continue

        q_emb = model.encode(q, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False, device=device)
        sims = util.cos_sim(q_emb, type_embs).flatten()
        ranked = torch.argsort(sims, descending=True).tolist()

        # ---------- Acc@1 ----------
        if ranked[0] in relevant:
            acc_hits += 1

        # ---------- MAP@k ----------
        hits = 0
        precisions = []
        for rank_pos, idx in enumerate(ranked[:k], start=1):
            if idx in relevant:
                hits += 1
                precisions.append(hits / rank_pos)
        ap = sum(precisions) / max(len(relevant), 1)
        maps.append(ap)

        # ---------- MRR@k ----------
        rr = 0.0
        for rank_pos, idx in enumerate(ranked[:k], start=1):
            if idx in relevant:
                rr = 1.0 / rank_pos
                break
        reciprocal_ranks.append(rr)

        # ---------- nDCG@k ----------
        dcg = 0.0
        for rank_pos, idx in enumerate(ranked[:k], start=1):
            rel = qrel.get(idx, 0)  # use graded relevance
            dcg += (2**rel - 1) / log2(rank_pos + 1)

        ideal_rels = sorted(qrel.values(), reverse=True)[:k]
        idcg = sum((2**rel - 1) / log2(i + 2) for i, rel in enumerate(ideal_rels)) if ideal_rels else 0.0
        ndcg = dcg / idcg if idcg > 0 else 0.0
        ndcgs.append(ndcg)

    n = len(maps)  # number of evaluated queries
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0

    mapk = sum(maps) / n
    acc1 = acc_hits / n
    mrrk = sum(reciprocal_ranks) / n
    ndcgk = sum(ndcgs) / n

    return mapk, acc1, mrrk, ndcgk


def main():
    set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load train/val data from separate files
    print(f"Loading training data from: {TRAIN_PATH}")
    train_recs = load_jsonl(TRAIN_PATH)
    
    print(f"Loading validation data from: {VAL_PATH}")
    val_recs = load_jsonl(VAL_PATH)

    print(f"Train: {len(train_recs)} | Val: {len(val_recs)}")
    
    # -------- Load base model --------
    model = SentenceTransformer("sentence-transformers/multi-qa-MiniLM-L6-cos-v1")
    print("Model device:", model.device)

    # Evaluation before finetuning (use validation max length)
    model.max_seq_length = VAL_MAX_SEQ_LEN
    map5, acc1, mrr5, ndcg5 = compute_metrics(model, val_recs, k=MAP_AT_K)
    print(
        f"[before finetuning] Val MAP@{MAP_AT_K}: {map5:.4f} | "
        f"Acc@1: {acc1:.4f} | "
        f"MRR@{MAP_AT_K}: {mrr5:.4f} | "
        f"nDCG@{MAP_AT_K}: {ndcg5:.4f}"
        )

    # -------- Stage 1: Contrastive (MNRL) --------
    print("\n=== Stage 1: Contrastive training (MultipleNegativesRankingLoss) ===")
    model.max_seq_length = TRAIN_MAX_SEQ_LEN  # Use training length
    s1_examples = build_stage1_examples(train_recs, pos_threshold=POS_THRESHOLD)
    print(f"Stage 1 examples: {len(s1_examples)}")
    s1_loader = DataLoader(s1_examples, batch_size=S1_BATCH, shuffle=True, drop_last=False)
    s1_loss = losses.MultipleNegativesRankingLoss(model)

    model.fit(
        train_objectives=[(s1_loader, s1_loss)],
        epochs=S1_EPOCHS,
        warmup_steps=S1_WARMUP,
        optimizer_params={'lr': S1_LR},
        show_progress_bar=True
    )

    # Quick eval after Stage 1 (switch to validation length)
    if val_recs:
        model.max_seq_length = VAL_MAX_SEQ_LEN
        map5, acc1, mrr5, ndcg5 = compute_metrics(model, val_recs, k=MAP_AT_K)
        print(
            f"[Stage 1] Val MAP@{MAP_AT_K}: {map5:.4f} | "
            f"Acc@1: {acc1:.4f} | "
            f"MRR@{MAP_AT_K}: {mrr5:.4f} | "
            f"nDCG@{MAP_AT_K}: {ndcg5:.4f}"
            )

    
    # -------- Stage 2: Pairwise (MarginMSELoss) --------
    print("\n=== Stage 2: Pairwise ranking (MarginMSELoss) ===")
    model.max_seq_length = TRAIN_MAX_SEQ_LEN  # Use training length
    s2_examples = build_stage2_examples(train_recs)
    print(f"Stage 2 examples: {len(s2_examples)}")
    s2_loader = DataLoader(s2_examples, batch_size=S2_BATCH, shuffle=True, drop_last=False)
    s2_loss = losses.MarginMSELoss(model)

    best_map = -1
    best_state = None
    
    for epoch in range(S2_EPOCHS):
        print(f"\n=== Stage 2 Epoch {epoch+1}/{S2_EPOCHS} ===")
    
        model.fit(
            train_objectives=[(s2_loader, s2_loss)],
            epochs=1,  # train one epoch at a time
            warmup_steps=S2_WARMUP,
            optimizer_params={'lr': S2_LR},
            show_progress_bar=True
        )
    
        # Evaluate after this epoch (switch to validation length)
        model.max_seq_length = VAL_MAX_SEQ_LEN
        map5, acc1, mrr5, ndcg5 = compute_metrics(model, val_recs, k=MAP_AT_K)
        print(f"[Epoch {epoch+1}] MAP@{MAP_AT_K}: {map5:.4f} | Acc@1: {acc1:.4f} | MRR@{MAP_AT_K}: {mrr5:.4f} | nDCG@{MAP_AT_K}: {ndcg5:.4f}")
    
        # Save the best checkpoint based on MAP
        if map5 > best_map:
            best_map = map5
            best_state = model.save(OUTPUT_DIR + "_best")
            print(f"✓ New best model saved! (MAP@{MAP_AT_K}: {map5:.4f})")
    
    # After all epochs
    print(f"\n{'='*60}")
    print(f"Best MAP@{MAP_AT_K}: {best_map:.4f}")
    print(f"Model saved at: {OUTPUT_DIR}_best/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()