#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, json, random, time, torch
import numpy as np
from tqdm import tqdm
from torch import nn
from torch.utils.data import DataLoader
from sentence_transformers import CrossEncoder, InputExample
from transformers import AutoTokenizer
from torch.utils.tensorboard import SummaryWriter

from data_util import *
from two_stage_pipeline import (
    prepare_stage2_input_from_val,
    rerank_candidates,
    compute_metrics_from_reranked
)

# ===================== Config =====================
SEED = 42

# Training
EPOCHS = 3                    # ← per your “yes”
BATCH_SIZE = 64
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0

# Segmented streaming
QUERIES_PER_SEGMENT = 100     # ← per your “yes”
VALIDATE_EVERY_N_SEGMENTS = 10# ← per your “yes”
MAX_PAIRS_PER_QUERY = 50
MAX_NEG_PER_POS = 5

# Paths
TRAIN_PATH = "chunk_ranking_train.jsonl"
VAL_PATH   = "chunk_ranking_val.jsonl"
OUTPUT_DIR = "checkpoints/cross_encoder_segment"
RUNS_DIR   = "runs/cross_encoder_training_segmented"

# Validation
QUICK_VAL_RATIO = 0.20  # fraction of validation set used for quick eval

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# ===================== Utils =====================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# ========== High-quality pair builder (no chunk cap) ==========
def build_pairwise_examples(records,
                            max_pairs_per_query: int = MAX_PAIRS_PER_QUERY,
                            max_neg_per_pos: int = MAX_NEG_PER_POS):
    """
    Builds (q, pos_chunk_text, neg_chunk_text) pairs from full original chunks.
    No chunk count limit, preserves strongest contrast signal.
    """
    examples = []
    total_skipped = 0

    for rec in records:
        content = rec["messages"][0]["content"]
        q = extract_question(content)
        chunks = extract_chunks_as_strings(content)  # ← NO cap

        qrel = {int(k): int(v) for k, v in rec["qrel"].items()}
        positives = [i for i, v in qrel.items() if v > 0 and i < len(chunks)]
        negatives = [i for i, v in qrel.items() if v == 0 and i < len(chunks)]

        if not positives or not negatives:
            total_skipped += 1
            continue

        # Control class explosion
        if len(negatives) > max_neg_per_pos * len(positives):
            negatives = random.sample(negatives, max_neg_per_pos * len(positives))

        pairs_for_this_query = []
        for pos_idx in positives:
            for neg_idx in negatives:
                pairs_for_this_query.append(
                    InputExample(texts=[q, chunks[pos_idx], chunks[neg_idx]], label=1.0)
                )

        if len(pairs_for_this_query) > max_pairs_per_query:
            pairs_for_this_query = random.sample(pairs_for_this_query, max_pairs_per_query)

        examples.extend(pairs_for_this_query)

    return examples, total_skipped

# ===================== Loss =====================
class PairwiseMarginLoss(nn.Module):
    """
    Margin ranking loss for pairwise learning.
    Ensures: score(q, pos) - score(q, neg) >= margin
    """
    def __init__(self, model: CrossEncoder, tokenizer: AutoTokenizer, margin: float = 1.0):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.loss_fn = nn.MarginRankingLoss(margin=margin)

    def _forward_pairs(self, queries, docs):
        inputs = self.tokenizer(
            queries, docs, padding=True, truncation=True,
            return_tensors="pt", max_length=512
        ).to(self.model.device)
        return self.model.model(**inputs).logits.view(-1)

    def forward(self, queries, pos_docs, neg_docs):
        pos_scores = self._forward_pairs(queries, pos_docs)
        neg_scores = self._forward_pairs(queries, neg_docs)
        y = torch.ones_like(pos_scores)
        return self.loss_fn(pos_scores, neg_scores, y)

# ===================== Collate =====================
def collate_fn(batch):
    q, pos, neg = [], [], []
    for ex in batch:
        q.append(ex.texts[0])
        pos.append(ex.texts[1])
        neg.append(ex.texts[2])
    return q, pos, neg

# ===================== Main =====================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(RUNS_DIR, exist_ok=True)

    set_seed(SEED)
    writer = SummaryWriter(log_dir=RUNS_DIR)

    print("=" * 70)
    print("CROSS-ENCODER TRAINING — High-Quality Pairs + Segmented Streaming")
    print("=" * 70)

    # Model / Tokenizer
    model = CrossEncoder(MODEL_NAME, num_labels=1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

    # Data
    train_records = load_jsonl(TRAIN_PATH)
    val_records   = load_jsonl(VAL_PATH)
    random.shuffle(val_records)

    # Validation sets (quick + full)
    val_data_full  = prepare_stage2_input_from_val(val_records)
    quick_size     = max(1, int(len(val_data_full) * QUICK_VAL_RATIO))
    val_data_quick = val_data_full[:quick_size]
    print(f"Validation: quick={len(val_data_quick)} | full={len(val_data_full)}")

    # Segmentation
    num_segments = (len(train_records) + QUERIES_PER_SEGMENT - 1) // QUERIES_PER_SEGMENT
    print(f"Train queries: {len(train_records)} → {num_segments} segments (~{QUERIES_PER_SEGMENT} each)")

    # Optimizer
    optimizer = torch.optim.AdamW(model.model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_fn = PairwiseMarginLoss(model, tokenizer, margin=1.0)

    best_mapk_quick = -1.0
    best_mapk_full  = -1.0
    best_epoch      = -1
    global_step     = 0

    for epoch in range(EPOCHS):
        random.shuffle(train_records)
        epoch_loss, epoch_batches = 0.0, 0
        epoch_start = time.time()

        for seg_idx in range(num_segments):
            s = seg_idx * QUERIES_PER_SEGMENT
            e = min((seg_idx + 1) * QUERIES_PER_SEGMENT, len(train_records))
            segment = train_records[s:e]

            # Build high-quality pairs ON THE FLY (no chunk cap)
            pairs, skipped = build_pairwise_examples(segment)
            if not pairs:
                print(f"[Seg {seg_idx+1}] No pairs (skipped={skipped}).")
                continue

            loader = DataLoader(pairs, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

            model.model.train()
            for q, p, n in tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS} | Seg {seg_idx+1}/{num_segments}", leave=False):
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(q, p, n)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.model.parameters(), MAX_GRAD_NORM)
                optimizer.step()

                epoch_loss += loss.item()
                epoch_batches += 1
                writer.add_scalar("Loss/Batch", loss.item(), global_step)
                global_step += 1

            # Free segment memory
            del pairs, loader
            torch.cuda.empty_cache()

            # Quick validation every N segments
            if (seg_idx + 1) % VALIDATE_EVERY_N_SEGMENTS == 0:
                model.model.eval()
                with torch.no_grad():
                    quick_reranked = rerank_candidates(val_data_quick, model, k=5)
                    q_mapk, q_acc1, q_mrrk, q_ndcgk = compute_metrics_from_reranked(quick_reranked, k=5)

                print(f"[Quick Val @ Epoch {epoch+1} Seg {seg_idx+1}] "
                      f"MAP@5={q_mapk:.4f} | Acc@1={q_acc1:.4f} | MRR@5={q_mrrk:.4f} | nDCG@5={q_ndcgk:.4f}")

                writer.add_scalar("ValQuick/MAP@5", q_mapk,   global_step)
                writer.add_scalar("ValQuick/Acc@1", q_acc1,   global_step)
                writer.add_scalar("ValQuick/MRR@5", q_mrrk,   global_step)
                writer.add_scalar("ValQuick/nDCG@5", q_ndcgk, global_step)

                if q_mapk > best_mapk_quick:
                    best_mapk_quick = q_mapk
                    model.save(OUTPUT_DIR)
                    print(f"✓ Saved BEST (Quick) @ Epoch {epoch+1}, Seg {seg_idx+1} | MAP@5={best_mapk_quick:.4f}")

        # Epoch summary
        avg_loss = epoch_loss / max(epoch_batches, 1)
        elapsed  = time.time() - epoch_start
        print(f"Epoch {epoch+1}/{EPOCHS} | Time: {elapsed:.1f}s | Avg Loss: {avg_loss:.4f}")
        writer.add_scalar("Loss/Epoch", avg_loss, epoch + 1)

        # Full validation after each epoch
        model.model.eval()
        with torch.no_grad():
            full_reranked = rerank_candidates(val_data_full, model, k=5)
            f_mapk, f_acc1, f_mrrk, f_ndcgk = compute_metrics_from_reranked(full_reranked, k=5)

        print(f"[Full Val @ Epoch {epoch+1}] MAP@5={f_mapk:.4f} | Acc@1={f_acc1:.4f} | "
              f"MRR@5={f_mrrk:.4f} | nDCG@5={f_ndcgk:.4f}")

        writer.add_scalar("ValFull/MAP@5", f_mapk,   epoch + 1)
        writer.add_scalar("ValFull/Acc@1", f_acc1,   epoch + 1)
        writer.add_scalar("ValFull/MRR@5", f_mrrk,   epoch + 1)
        writer.add_scalar("ValFull/nDCG@5", f_ndcgk, epoch + 1)

        if f_mapk > best_mapk_full:
            best_mapk_full = f_mapk
            best_epoch = epoch + 1
            model.save(OUTPUT_DIR)
            print(f"✓ Saved BEST (Full) @ Epoch {epoch+1} | MAP@5={best_mapk_full:.4f}")

    print("=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print(f"Best MAP@5 (Full): {best_mapk_full:.4f} (Epoch {best_epoch})")
    print(f"Model saved to: {OUTPUT_DIR}")
    writer.close()

if __name__ == "__main__":
    main()
