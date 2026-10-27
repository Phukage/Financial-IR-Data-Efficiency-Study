#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json, random, torch
import numpy as np
from tqdm import tqdm
from torch import nn
from torch.utils.data import DataLoader
from sentence_transformers import CrossEncoder, InputExample
from transformers import get_linear_schedule_with_warmup, AutoTokenizer

from data_util import *
from two_stage_pipeline import prepare_stage2_input_from_val, rerank_candidates, compute_metrics_from_reranked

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
    '2v1': 0.45,
    '2v0': 0.35,
    '1v0': 0.20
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

# ---------- Sub-chunk splitter ----------
def chunk_text_capped(text, tokenizer, label, max_len=512, overlap=50):
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) <= max_len:
        return [text]

    max_chunks_by_label = {2: 2, 1: 4, 0: 5}
    max_chunks = max_chunks_by_label.get(label, 3)
    chunks, start = [], 0

    while start < len(tokens) and len(chunks) < max_chunks:
        end = min(start + max_len, len(tokens))
        chunk_tokens = tokens[start:end]
        chunks.append(tokenizer.decode(chunk_tokens, skip_special_tokens=True))
        if end == len(tokens):
            break
        start = end - overlap
    return chunks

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
            subchunks = chunk_text_capped(c, tokenizer, label)
            if label == 2:
                pos2.extend(subchunks)
            elif label == 1:
                pos1.extend(subchunks)
            else:
                neg0.extend(subchunks)

        if not pos2 or not neg0:
            total_skipped += 1
            continue

        query_pairs, count_21, count_20, count_10 = [], 0, 0, 0

        # 2v1
        if pos1 and target_21 > 0:
            pos2_sample = random.sample(pos2, min(len(pos2), max(1, target_21 // 4)))
            for p in pos2_sample:
                for n in random.sample(pos1, min(len(pos1), 4)):
                    if count_21 >= target_21:
                        break
                    query_pairs.append(InputExample(texts=[q, p, n], label=1.0))
                    count_21 += 1

        # 2v0
        if target_20 > 0:
            pos2_sample = random.sample(pos2, min(len(pos2), max(1, target_20 // 4)))
            for p in pos2_sample:
                for n in random.sample(neg0, min(len(neg0), 4)):
                    if count_20 >= target_20:
                        break
                    query_pairs.append(InputExample(texts=[q, p, n], label=1.0))
                    count_20 += 1

        # 1v0
        if pos1 and target_10 > 0:
            pos1_sample = random.sample(pos1, min(len(pos1), max(1, target_10 // 3)))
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
    quick_val_records = val_records[:int(len(val_records) * QUICK_VAL_RATIO)]
    val_data_quick = prepare_stage2_input_from_val(quick_val_records)

    num_segments = (len(train_records) + QUERIES_PER_SEGMENT - 1) // QUERIES_PER_SEGMENT
    print(f"Dataset split into {num_segments} segments (~{QUERIES_PER_SEGMENT} queries each)")

    total_steps = num_segments * (MAX_PAIRS_PER_QUERY * EPOCHS // BATCH_SIZE)
    warmup_steps = max(1, int(total_steps * WARMUP_RATIO))

    optimizer = torch.optim.AdamW(model.model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    #scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    loss_fn = PairwiseMarginLoss(model, tokenizer)

    best_mapk = -1.0
    best_epoch = -1
    global_step = 0

    print("\n" + "=" * 60)
    print("STREAMING TRAINING START")
    print("=" * 60 + "\n")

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
                #scheduler.step()
                total_loss += loss.item()
                total_batches += 1

            del pairs, loader
            torch.cuda.empty_cache()
            global_step += 1

            if global_step % VALIDATE_EVERY_N_SEGMENTS == 0:
                model.model.eval()
                with torch.no_grad():
                    quick_reranked = rerank_candidates(val_data_quick, model, k=5)
                    q_mapk, q_acc1, q_mrrk, q_ndcgk = compute_metrics_from_reranked(quick_reranked, k=5)
                print(f"[Quick Validation @ step {global_step}] MAP@5: {q_mapk:.4f} | Acc@1: {q_acc1:.4f} | MRR@5: {q_mrrk:.4f} | nDCG@5: {q_ndcgk:.4f}")

                if q_mapk > best_mapk:
                    best_mapk = q_mapk
                    best_epoch = epoch + 1
                    model.save(OUTPUT_DIR)
                    print(f"Best model saved (Epoch {epoch+1}, Step {global_step}, MAP@5={best_mapk:.4f})")

        avg_loss = total_loss / max(total_batches, 1)
        print(f"\nEpoch {epoch+1}/{EPOCHS} | Avg Loss: {avg_loss:.4f}")

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Best MAP@5: {best_mapk:.4f} (Epoch {best_epoch})")
    print(f"Model saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
