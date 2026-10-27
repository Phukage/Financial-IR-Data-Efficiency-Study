#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json, random, torch
import numpy as np
from tqdm import tqdm
from torch import nn
from torch.utils.data import DataLoader
from sentence_transformers import CrossEncoder, InputExample
from transformers import AutoTokenizer
from torch.utils.tensorboard import SummaryWriter

from data_util import *
from two_stage_pipeline import rerank_candidates, compute_metrics_from_reranked

# ---------- Config ----------
SEED = 42
EPOCHS = 5
BATCH_SIZE = 64
LEARNING_RATE = 3e-5
WARMUP_RATIO = 0.10
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0
OUTPUT_DIR = "checkpoints/single_stage_cross_encoder"

PAIR_RATIOS = {
    '2v1': 0.60,
    '2v0': 0.10,
    '1v0': 0.30
}

QUICK_VAL_RATIO = 0.2
QUERIES_PER_SEGMENT = 100
MAX_PAIRS_PER_QUERY = 50
VALIDATE_EVERY_N_SEGMENTS = 10

# ---------- Utils ----------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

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

# ---------- Balanced Pair Builder ----------
def build_balanced_pairs(records, tokenizer, pair_ratios, max_pairs_per_query=50):
    examples, total_skipped = [], 0
    target_21 = int(max_pairs_per_query * pair_ratios['2v1'])
    target_20 = int(max_pairs_per_query * pair_ratios['2v0'])
    target_10 = int(max_pairs_per_query * pair_ratios['1v0'])

    for rec in records:
        q = extract_question(rec["messages"][0]["content"])
        raw_chunks = extract_chunks_as_strings(rec["messages"][0]["content"])
        qrel = {int(k): int(v) for k, v in rec["qrel"].items()}

        pos2, pos1, neg0 = [], [], []
        for idx, c in enumerate(raw_chunks):
            label = qrel.get(idx, 0)
            subchunks = chunk_text_capped(c, tokenizer, label, query=q)
            if label == 2:
                pos2.extend(subchunks)
            elif label == 1:
                pos1.extend(subchunks)
            else:
                neg0.extend(subchunks)

        if not pos2 or not neg0:
            total_skipped += 1
            continue

        query_pairs = []
        count_21 = count_20 = count_10 = 0

        if pos1 and target_21 > 0:
            pos2_sample = random.sample(pos2, min(len(pos2), 4))
            for p in pos2_sample:
                for n in random.sample(pos1, min(len(pos1), 4)):
                    if count_21 >= target_21:
                        break
                    query_pairs.append(InputExample(texts=[q, p, n], label=1.0))
                    count_21 += 1

        if target_20 > 0:
            pos2_sample = random.sample(pos2, min(len(pos2), 1))
            for p in pos2_sample:
                for n in random.sample(neg0, min(len(neg0), 2)):
                    if count_20 >= target_20:
                        break
                    query_pairs.append(InputExample(texts=[q, p, n], label=1.0))
                    count_20 += 1

        if pos1 and target_10 > 0:
            pos1_sample = random.sample(pos1, min(len(pos1), 3))
            for p in pos1_sample:
                for n in random.sample(neg0, min(len(neg0), 3)):
                    if count_10 >= target_10 or len(query_pairs) >= max_pairs_per_query:
                        break
                    query_pairs.append(InputExample(texts=[q, p, n], label=1.0))
                    count_10 += 1

        examples.extend(query_pairs)
    return examples

# ---------- Loss ----------
class PairwiseMarginLoss(nn.Module):
    def __init__(self, model: CrossEncoder, tokenizer: AutoTokenizer, margin=1.0):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.loss_fn = nn.MarginRankingLoss(margin=margin)

    def _forward_pairs(self, queries, docs):
        inputs = self.tokenizer(
            queries, docs, padding=True, truncation=True,
            return_tensors="pt", max_length=512
        ).to(self.model.device)
        return self.model.model(**inputs).logits.squeeze(-1)

    def forward(self, queries, pos_docs, neg_docs):
        pos_scores = self._forward_pairs(queries, pos_docs)
        neg_scores = self._forward_pairs(queries, neg_docs)
        y = torch.ones_like(pos_scores)
        return self.loss_fn(pos_scores, neg_scores, y)

def collate_fn(batch):
    q, pos, neg = [], [], []
    for ex in batch:
        q.append(ex.texts[0])
        pos.append(ex.texts[1])
        neg.append(ex.texts[2])
    return q, pos, neg

# ---------- Main ----------
def main():
    set_seed(SEED)
    writer = SummaryWriter(log_dir="runs/cross_encoder_training")

    print("=" * 60)
    print("SINGLE-STAGE CROSS-ENCODER TRAINING (SEGMENTED)")
    print("=" * 60)

    model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    model = CrossEncoder(model_name, num_labels=1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.model.to(device)

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    train_records = load_jsonl("chunk_ranking_train.jsonl")
    val_records = load_jsonl("chunk_ranking_val.jsonl")
    random.shuffle(val_records)

    val_data_full = prepare_stage2_input_from_val(val_records)
    quick_size = int(len(val_data_full) * QUICK_VAL_RATIO)
    val_data_quick = val_data_full[:quick_size]

    
    

    num_segments = (len(train_records) + QUERIES_PER_SEGMENT - 1) // QUERIES_PER_SEGMENT
    print(f"Dataset split into {num_segments} segments (~{QUERIES_PER_SEGMENT} queries each)")

    optimizer = torch.optim.AdamW(model.model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_fn = PairwiseMarginLoss(model, tokenizer)

    best_mapk_quick = -1.0
    best_mapk_full = -1.0
    best_epoch = -1
    global_step = 0

    print("=" * 60)
    print("STREAMING TRAINING START")
    print("=" * 60)

    for epoch in range(EPOCHS):
        random.shuffle(train_records)
        total_loss = 0.0
        total_batches = 0

        for seg_idx in range(num_segments):
            start = seg_idx * QUERIES_PER_SEGMENT
            end = min((seg_idx + 1) * QUERIES_PER_SEGMENT, len(train_records))
            segment = train_records[start:end]

            pairs = build_balanced_pairs(segment, tokenizer, pair_ratios=PAIR_RATIOS, max_pairs_per_query=MAX_PAIRS_PER_QUERY)
            if not pairs:
                continue

            loader = DataLoader(pairs, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
            model.model.train()
            for q, p, n in tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS} | Segment {seg_idx+1}/{num_segments}", leave=False):
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(q, p, n)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.model.parameters(), MAX_GRAD_NORM)
                optimizer.step()

                total_loss += loss.item()
                total_batches += 1
                writer.add_scalar("Loss/Batch", loss.item(), global_step)
                global_step += 1

            del pairs, loader
            torch.cuda.empty_cache()

            # Quick validation every N segments
            if (seg_idx + 1) % VALIDATE_EVERY_N_SEGMENTS == 0:
                model.model.eval()
                with torch.no_grad():
                    quick_reranked = rerank_candidates(val_data_quick, model, k=5)
                    q_mapk, q_acc1, q_mrrk, q_ndcgk = compute_metrics_from_reranked(quick_reranked, k=5)
                print(f"[Quick Validation @ Segment {seg_idx+1}] MAP@5: {q_mapk:.4f} | Acc@1: {q_acc1:.4f} | MRR@5: {q_mrrk:.4f} | nDCG@5: {q_ndcgk:.4f}")

                writer.add_scalar("Validation/MAP@5", q_mapk, global_step)
                writer.add_scalar("Validation/Acc@1", q_acc1, global_step)
                writer.add_scalar("Validation/MRR@5", q_mrrk, global_step)
                writer.add_scalar("Validation/nDCG@5", q_ndcgk, global_step)

                if q_mapk > best_mapk_quick:
                    best_mapk_quick = q_mapk
                    model.save(OUTPUT_DIR)
                    print(f"Best model (Quick) saved (Epoch {epoch+1}, Segment {seg_idx+1}, MAP@5={best_mapk_quick:.4f})")

        avg_loss = total_loss / max(total_batches, 1)
        print(f"Epoch {epoch+1}/{EPOCHS} | Avg Loss: {avg_loss:.4f}")
        writer.add_scalar("Loss/Epoch", avg_loss, epoch + 1)
        writer.add_scalar("Loss/Epoch_Avg", avg_loss, epoch + 1)

        # Full validation after each epoch
        model.model.eval()
        with torch.no_grad():
            full_reranked = rerank_candidates(val_data_full, model, k=5)
            f_mapk, f_acc1, f_mrrk, f_ndcgk = compute_metrics_from_reranked(full_reranked, k=5)

        print(f"[Full Validation @ Epoch {epoch+1}] MAP@5: {f_mapk:.4f} | Acc@1: {f_acc1:.4f} | MRR@5: {f_mrrk:.4f} | nDCG@5: {f_ndcgk:.4f}")

        writer.add_scalar("FullVal/MAP@5", f_mapk, epoch + 1)
        writer.add_scalar("FullVal/Acc@1", f_acc1, epoch + 1)
        writer.add_scalar("FullVal/MRR@5", f_mrrk, epoch + 1)
        writer.add_scalar("FullVal/nDCG@5", f_ndcgk, epoch + 1)

        if f_mapk > best_mapk_full:
            best_mapk_full = f_mapk
            best_epoch = epoch + 1
            model.save(OUTPUT_DIR)
            print(f"New best model (Full) saved (Epoch {epoch+1}, MAP@5={best_mapk_full:.4f})")

    print("=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Best MAP@5 (Full): {best_mapk_full:.4f} (Epoch {best_epoch})")
    print(f"Model saved to: {OUTPUT_DIR}")

    writer.close()

if __name__ == "__main__":
    main()
