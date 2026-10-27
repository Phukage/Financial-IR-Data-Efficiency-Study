#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# FINAL: Train reranker on Stage 1 candidates (not raw training data)

import json, random, torch, os, sys, math
import numpy as np
from typing import List, Dict, Any
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from sentence_transformers import CrossEncoder, SentenceTransformer, InputExample, util
from torch import nn
from transformers import get_linear_schedule_with_warmup

from data_util import *
from two_stage_pipeline import rerank_candidates, compute_metrics_from_reranked

# ---------- Global Config ----------
OUTPUT_DIR = "checkpoints/reranker_stage1_candidates_final"
FINETUNED_RETRIEVER = "checkpoints/retriever_finetuned_ep2_recall0.875_top80/epoch_2"
FINETUNED_RERANKER_PATH = "checkpoints/finetuned_reranker_hardmining/epoch_1"

TRAIN_DATA_PATH = "chunk_ranking_train.jsonl"
VAL_DATA_PATH = "chunk_ranking_val.jsonl"
CANDIDATE_DEPTH = 120

SEED = 42
EPOCHS = 5
LR = 2e-5
BATCH_SIZE = 64
WARMUP_STEPS = 100
VALIDATE_SEGMENTS = 5
MAX_SEQ_LEN = 400

# Hard negative mining config
HARD_NEG_PERCENTILE = 90  # Only mine top 10% hardest negatives
HARD_NEG_MAX_PER_QUERY = 100

os.makedirs(OUTPUT_DIR, exist_ok=True)
log_file_path = os.path.join(OUTPUT_DIR, "train.log")

class Tee:
    def __init__(self, *files):
        self.files = files
    def write(self, text):
        for f in self.files:
            f.write(text)
            f.flush()
    def flush(self):
        for f in self.files:
            f.flush()

log_file = open(log_file_path, "w", encoding="utf-8")
sys.stdout = sys.stderr = Tee(sys.stdout, log_file)

print(f"Logging to {log_file_path}")

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def forward_pass(model, pairs):
    tokenizer = model.tokenizer
    inputs = tokenizer(
        pairs,
        padding=True,
        truncation=True,
        return_tensors="pt",
        max_length=512
    ).to(model.device)
    logits = model.model(**inputs).logits.squeeze(-1)
    return logits

# ---------- Graded Margin Loss ----------
class GradedMarginLoss(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, queries, pos_docs, neg_docs, pos_labels):
        pos_pairs = [[q, p] for q, p in zip(queries, pos_docs)]
        neg_pairs = [[q, n] for q, n in zip(queries, neg_docs)]
        
        pos_scores = forward_pass(self.model, pos_pairs)
        neg_scores = forward_pass(self.model, neg_pairs)
        
        margins = torch.tensor([float(label) for label in pos_labels], 
                              device=pos_scores.device, dtype=pos_scores.dtype)
        
        margin_loss = torch.nn.functional.relu(neg_scores - pos_scores + margins).mean()
        return margin_loss

# ---------- Stage 1: Generate Candidates ----------
def generate_stage1_candidates(
    records: List[Dict[str, Any]],
    retriever_name: str,
    candidate_depth: int = 120,
    batch_size: int = 128,
    max_seq_len: int = 400
) -> List[Dict[str, Any]]:
    """
    Generate Stage 1 candidates for training/validation.
    Returns pool with candidates and qrel in CANDIDATE INDEX SPACE.
    """
    retriever = SentenceTransformer(retriever_name)
    retriever.max_seq_length = max_seq_len
    device = retriever.device
    pool = []
    
    for i, ex in enumerate(tqdm(records, desc="Stage 1: Dense Retrieval", file=sys.__stdout__)):
        sample_id = ex.get("_id") or ex.get("uuid") or ex.get("id") or f"sample_{i}"
        content = ex["messages"][0]["content"]
        query = extract_question(content)
        chunks = extract_chunks_as_strings(content)
        qrel = {int(k): int(v) for k, v in ex.get("qrel", {}).items()}
        
        if not query or not chunks:
            continue
        
        # Dense retrieval: get top-K candidates
        embs = retriever.encode([query] + chunks, convert_to_tensor=True,
                               show_progress_bar=False, device=device, batch_size=batch_size)
        q_emb, chunk_embs = embs[0], embs[1:]
        scores = util.cos_sim(q_emb, chunk_embs)[0].cpu().numpy()
        ranked_indices = np.argsort(-scores)[:candidate_depth]
        
        # Map original chunk indices to candidate indices
        orig_to_cand = {int(orig_idx): cand_idx for cand_idx, orig_idx in enumerate(ranked_indices)}
        
        # Map qrel to candidate index space
        qrel_in_candidates = {}
        for orig_idx, label in qrel.items():
            orig_idx = int(orig_idx)
            if orig_idx in orig_to_cand:
                cand_idx = orig_to_cand[orig_idx]
                qrel_in_candidates[cand_idx] = label
        
        candidates = [chunks[int(i)] for i in ranked_indices]
        
        pool.append({
            "uuid": sample_id,
            "query": query,
            "candidates": candidates,
            "qrel": qrel_in_candidates,  # IN CANDIDATE SPACE
            "original_indices": [int(i) for i in ranked_indices],
            "total_chunks": len(chunks)
        })
    
    return pool

# ---------- Mine Hard Negatives from Stage 1 Candidates ----------
def mine_hard_negatives(
    stage1_pool: List[Dict[str, Any]],
    model,
    percentile: int = 90,
    max_per_query: int = 100
) -> Dict[str, Dict]:
    """Mine hard negatives from Stage 1 candidates."""
    hard_negs = {}
    
    for pool_idx, entry in enumerate(tqdm(stage1_pool, desc="Mining hard negatives", file=sys.__stdout__)):
        query = entry["query"]
        candidates = entry["candidates"]
        qrel = entry["qrel"]
        uuid = entry["uuid"]
        
        # Get negatives in candidate space
        negatives = [i for i in range(len(candidates)) if i not in qrel or qrel.get(i, 0) == 0]
        if not negatives:
            continue
        
        # Score negatives
        neg_pairs = [[query, candidates[i]] for i in negatives]
        scores = model.predict(neg_pairs, batch_size=64)
        
        # Mine hard negatives (top percentile)
        threshold = np.percentile(scores, percentile)
        hard = [neg_idx for j, neg_idx in enumerate(negatives) if scores[j] > threshold]
        
        if hard:
            hard_negs[f"{uuid}_{pool_idx}"] = {
                "hard_negs": hard[:max_per_query],
                "num_candidates": len(candidates)
            }
    
    print(f"Found hard negatives in {len(hard_negs)}/{len(stage1_pool)} queries")
    return hard_negs

# ---------- Build Pairs from Stage 1 Candidates ----------
def build_pairs(
    stage1_pool: List[Dict[str, Any]],
    hard_negatives: Dict[str, Dict],
    max_pairs_per_query: int = 50
) -> List[InputExample]:
    """Build training pairs from Stage 1 candidates with hard negatives."""
    examples = []
    skipped = 0
    label_stats = {"label_1": 0, "label_2": 0}
    
    for pool_idx, entry in enumerate(tqdm(stage1_pool, desc="Building pairs", file=sys.__stdout__)):
        query = entry["query"]
        candidates = entry["candidates"]
        qrel = entry["qrel"]
        uuid = entry["uuid"]
        
        positives = [i for i, v in qrel.items() if v > 0]
        hard_entry = hard_negatives.get(f"{uuid}_{pool_idx}")
        
        if not positives or not hard_entry:
            skipped += 1
            continue
        
        hard_negs = hard_entry["hard_negs"]
        pairs_for_query = []
        
        for pos_idx in positives:
            if not (0 <= pos_idx < len(candidates)):
                continue
            
            pos_label = qrel[pos_idx]
            pos_chunk = candidates[pos_idx]
            
            for hard_neg_idx in hard_negs:
                if not (0 <= hard_neg_idx < len(candidates)):
                    continue
                
                neg_chunk = candidates[hard_neg_idx]
                
                pairs_for_query.append(
                    InputExample(
                        texts=[query, pos_chunk, neg_chunk],
                        label=float(pos_label)
                    )
                )
                
                if pos_label == 1:
                    label_stats["label_1"] += 1
                else:
                    label_stats["label_2"] += 1
        
        if len(pairs_for_query) > max_pairs_per_query:
            pairs_for_query = random.sample(pairs_for_query, max_pairs_per_query)
        
        examples.extend(pairs_for_query)
    
    print(f"Built {len(examples)} pairs from {len(stage1_pool)} queries (skipped {skipped})")
    print(f"Label 1: {label_stats['label_1']}, Label 2: {label_stats['label_2']}")
    return examples

def collate_fn(batch):
    queries, pos_docs, neg_docs, pos_labels = [], [], [], []
    for ex in batch:
        queries.append(ex.texts[0])
        pos_docs.append(ex.texts[1])
        neg_docs.append(ex.texts[2])
        pos_labels.append(ex.label)
    return queries, pos_docs, neg_docs, pos_labels

# ---------- Main Training ----------
def train():
    set_seed(SEED)
    writer = SummaryWriter(log_dir="runs/stage1_candidates")
    
    model = CrossEncoder(FINETUNED_RERANKER_PATH, num_labels=1)
    model.model.to("cuda")
    
    # Load data
    train_recs = load_jsonl(TRAIN_DATA_PATH)
    val_recs = load_jsonl(VAL_DATA_PATH)
    train_recs = random.sample(train_recs, len(train_recs) // 40)
    val_recs = random.sample(val_recs, len(val_recs) // 10)
    print(f"Train: {len(train_recs)} | Val: {len(val_recs)}")
    
    # Generate Stage 1 candidates ONCE
    print("\n[STEP 0] Generating Stage 1 candidates for training...")
    train_pool = generate_stage1_candidates(train_recs, FINETUNED_RETRIEVER, CANDIDATE_DEPTH)
    
    print("\n[STEP 0] Generating Stage 1 candidates for validation...")
    val_pool = generate_stage1_candidates(val_recs, FINETUNED_RETRIEVER, CANDIDATE_DEPTH)
    
    loss_fn = GradedMarginLoss(model)
    optimizer = torch.optim.AdamW(model.model.parameters(), lr=LR, weight_decay=0.01)
    
    # Training loop
    for epoch in range(EPOCHS):
        print(f"\n{'='*70}\nEPOCH {epoch+1}/{EPOCHS}\n{'='*70}")
        
        # Step 1: Mine hard negatives
        print("\n[STEP 1] Mining hard negatives...")
        model.model.eval()
        hard_negs = mine_hard_negatives(train_pool, model, HARD_NEG_PERCENTILE, HARD_NEG_MAX_PER_QUERY)
        model.model.train()
        
        # Step 2: Build pairs
        print("\n[STEP 2] Building training pairs...")
        pairs = build_pairs(train_pool, hard_negs, max_pairs_per_query=50)
        
        if not pairs:
            print("No pairs, skipping epoch")
            continue
        
        # Step 3: Train
        print("\n[STEP 3] Training...")
        loader = DataLoader(pairs, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, collate_fn=collate_fn)
        
        total_steps = math.ceil(len(pairs) / BATCH_SIZE)
        scheduler = get_linear_schedule_with_warmup(optimizer, WARMUP_STEPS, total_steps)
        
        total_loss = 0.0
        for step, (queries, pos_docs, neg_docs, pos_labels) in enumerate(tqdm(loader, desc="Training", file=sys.__stdout__)):
            optimizer.zero_grad()
            loss = loss_fn(queries, pos_docs, neg_docs, pos_labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            
            # Mid-epoch validation
            if step != 0 and step % max(1, len(loader) // VALIDATE_SEGMENTS) == 0:
                model.model.eval()
                results = rerank_candidates(val_pool, model, k=5, batch_size=32)
                mapk, acc1, mrrk, ndcgk = compute_metrics_from_reranked(results, k=5)
                print(f"[Step {step}] MAP@5: {mapk:.4f} | Acc@1: {acc1:.4f} | MRR@5: {mrrk:.4f} | nDCG@5: {ndcgk:.4f}")
                model.model.train()
        
        avg_loss = total_loss / len(loader)
        print(f"\nEpoch {epoch+1} Avg Loss: {avg_loss:.4f}")
        writer.add_scalar("Loss/train", avg_loss, epoch)
        
        # Full validation
        print("\n[STEP 4] Full validation...")
        model.model.eval()
        results = rerank_candidates(val_pool, model, k=5, batch_size=32)
        mapk, acc1, mrrk, ndcgk = compute_metrics_from_reranked(results, k=5)
        
        print(f"\n{'='*70}")
        print(f"[Val Epoch {epoch+1}]")
        print(f"MAP@5:  {mapk:.4f}")
        print(f"Acc@1:  {acc1:.4f}")
        print(f"MRR@5:  {mrrk:.4f}")
        print(f"nDCG@5: {ndcgk:.4f}")
        print(f"{'='*70}\n")
        
        writer.add_scalar("Val/MAP@5", mapk, epoch)
        writer.add_scalar("Val/Acc@1", acc1, epoch)
        writer.add_scalar("Val/MRR@5", mrrk, epoch)
        writer.add_scalar("Val/nDCG@5", ndcgk, epoch)
        
        epoch_dir = f"{OUTPUT_DIR}/epoch_{epoch+1}"
        model.save(epoch_dir)
        print(f"Checkpoint saved: {epoch_dir}")
    
    writer.close()
    print("Training complete!")

if __name__ == "__main__":
    train()