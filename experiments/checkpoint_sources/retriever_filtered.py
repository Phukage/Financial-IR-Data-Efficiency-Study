#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import random
import math
import torch
import numpy as np
from tqdm import tqdm
from typing import List, Dict
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from sentence_transformers import SentenceTransformer, InputExample, losses, models, util
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from data_util import *

# ===================== Configuration =====================
SEED = 42
EPOCHS = 3
BATCH_SIZE = 64
LEARNING_RATE = 2e-5
WARMUP_RATIO = 0.10
WEIGHT_DECAY = 0.01
MAX_NORM = 1.0

RETRIEVER_MODEL = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
OUTPUT_DIR = "checkpoints/retriever_finetuned"

QUICK_VAL_RATIO = 0.2
VALIDATE_EVERY_N_SEGMENTS = 100
QUERIES_PER_SEGMENT = 200

MAX_POS_PER_QUERY = 3

CANDIDATE_CHUNK_DEPTH = 80
MAX_SUBCHUNKS_PER_CHUNK = 1
EVAL_BATCH_SIZE = 256




def stage1_recall_sweep(
    model: SentenceTransformer,
    records: List[Dict],
    tokenizer: AutoTokenizer,
    device: str = "cpu",
    candidate_depth_list=None
):
    """
    Stage-1 recall sweep before fine-tuning.
    Tests how different candidate_chunk_depth values affect per-query recall.
    """
    if candidate_depth_list is None:
        candidate_depth_list = [40, 60, 80]

    print("Running Stage-1 baseline recall sweep...")
    results = []

    for depth in candidate_depth_list:
        with torch.no_grad():
            recall = evaluate_candidate_recall(
                model,
                records,
                tokenizer,
                device=device,
                candidate_chunk_depth=depth
            )
        results.append((depth, recall))
        print(f"[Stage-1 Baseline] depth={depth:3d}: Avg Recall={recall:.3f}")

    return results




# ===================== HELPER FUNCTION (Put outside main logic) =====================
def is_valid_chunk(chunk: str, min_len: int = 50, max_len: int = 2000) -> bool:
    """
    Filter out low-quality chunks.
    
    Removes:
    - Chunks < 50 characters (too short)
    - Chunks > 2000 characters (too long)
    - Chunks < 10 words (incomplete)
    """
    if not chunk or len(chunk.strip()) < min_len:
        return False
    if len(chunk) > max_len:
        return False
    if len(chunk.split()) < 10:
        return False
    return True



# ===================== Build Training Data =====================

def build_retriever_examples(records: List[Dict]) -> List[InputExample]:
    """
    
    What's new:
    1. Filters out low-quality chunks (too short, too long, etc.)
    2. Tracks statistics so you can see what's happening

    """
    examples = []
    stats = {
        "total_records": len(records),
        "skipped_no_positives": 0,
        "filtered_chunks": 0,
        "total_examples": 0,
    }
    
    for rec in records:
        query = extract_question(rec["messages"][0]["content"])
        chunks = extract_chunks_as_strings(rec["messages"][0]["content"])
        qrel = {int(k): int(v) for k, v in rec["qrel"].items()}

        # IMPROVEMENT: Filter chunks for quality
        positives = [
            chunks[idx] for idx, lbl in qrel.items() 
            if lbl > 0 and idx < len(chunks) and is_valid_chunk(chunks[idx])
        ]
        
        # Track what was filtered
        all_positives = [chunks[idx] for idx, lbl in qrel.items() if lbl > 0 and idx < len(chunks)]
        stats["filtered_chunks"] += len(all_positives) - len(positives)
        
        if not positives:
            stats["skipped_no_positives"] += 1
            continue
        
        random.shuffle(positives)
        for pos in positives[:MAX_POS_PER_QUERY]:
            examples.append(InputExample(texts=[query, pos]))
            stats["total_examples"] += 1
    
    # Print statistics
    print("\n" + "="*50)
    print("=== Example Building Statistics (v2) ===")
    print("="*50)
    print(f"Total records processed:     {stats['total_records']}")
    print(f"Records skipped (no data):   {stats['skipped_no_positives']}")
    print(f"Chunks filtered (low qual):  {stats['filtered_chunks']}")
    print(f"Total examples created:      {stats['total_examples']}")
    print(f"Data utilization:            {(stats['total_records'] - stats['skipped_no_positives']) / max(1, stats['total_records']) * 100:.1f}%")
    print("="*50 + "\n")
    
    return examples



# ===================== Candidate Recall Evaluation =====================
def evaluate_candidate_recall(
    model: SentenceTransformer,
    records: List[Dict],
    tokenizer: AutoTokenizer,
    device: str = "cpu",
    candidate_chunk_depth: int = CANDIDATE_CHUNK_DEPTH,
    max_subchunks_per_chunk: int = MAX_SUBCHUNKS_PER_CHUNK,
    batch_size: int = EVAL_BATCH_SIZE
):
    per_query_recalls = []

    for rec in tqdm(records, desc="Evaluating candidate recall"):
        query = extract_question(rec["messages"][0]["content"])
        chunks = extract_chunks_as_strings(rec["messages"][0]["content"])
        qrel = {int(k): int(v) for k, v in rec["qrel"].items()}

        if not query or not chunks:
            continue

        # Step 1: Subchunk
        subchunks, subchunk_to_chunk = [], []
        for chunk_idx, chunk in enumerate(chunks):
            pieces = chunk_text(chunk, tokenizer, max_len=400, overlap=80)
            subchunks.extend(pieces)
            subchunk_to_chunk.extend([chunk_idx] * len(pieces))
        if not subchunks:
            continue

        # Step 2: Encode query and subchunks
        q_emb = model.encode([query], convert_to_tensor=True, device=device, batch_size=1)
        sc_embs = model.encode(subchunks, convert_to_tensor=True, device=device, batch_size=batch_size)
        scores = util.cos_sim(q_emb, sc_embs)[0].cpu().numpy()

        # Step 3: Collapse scores to chunk level
        chunk_scores = {}
        for sc_idx, score in enumerate(scores):
            cid = subchunk_to_chunk[sc_idx]
            if cid not in chunk_scores or score > chunk_scores[cid]:
                chunk_scores[cid] = score

        # Step 4: Select top-N chunks
        top_chunks = sorted(chunk_scores.items(), key=lambda x: x[1], reverse=True)[:candidate_chunk_depth]
        top_chunk_ids = {cid for cid, _ in top_chunks}

        # Step 5: Limit subchunks per chunk
        ranked_subchunks = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        chunk_subchunks = {cid: [] for cid in top_chunk_ids}
        for sc_idx, score in ranked_subchunks:
            cid = subchunk_to_chunk[sc_idx]
            if cid in top_chunk_ids and len(chunk_subchunks[cid]) < max_subchunks_per_chunk:
                chunk_subchunks[cid].append(score)

        # Step 6: Per-query recall
        final_candidate_chunks = set(chunk_subchunks.keys())
        relevant = {i for i, v in qrel.items() if v >= 1}
        if relevant:
            recall = len(relevant & final_candidate_chunks) / len(relevant)
            per_query_recalls.append(recall)

    avg_recall = sum(per_query_recalls) / len(per_query_recalls) if per_query_recalls else 0.0
    return avg_recall

# ===================== Training Loop =====================
def main():
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    writer = SummaryWriter(log_dir="runs/retriever_finetuning")

    tokenizer = AutoTokenizer.from_pretrained(RETRIEVER_MODEL, use_fast=True)

    # Model
    word_model = models.Transformer(RETRIEVER_MODEL)
    pooling = models.Pooling(word_model.get_word_embedding_dimension(), pooling_mode_mean_tokens=True)
    model = SentenceTransformer(modules=[word_model, pooling]).to(device)

    # Data
    train_records = load_jsonl("chunk_ranking_train.jsonl")
    val_records = load_jsonl("chunk_ranking_val.jsonl")
    random.shuffle(val_records)
    quick_val_records = val_records[:int(len(val_records) * QUICK_VAL_RATIO)]

    '''
    # Baseline recall sweep before fine-tuning (on 20% validation data)
    stage1_recall_sweep(
        model=model,
        records=quick_val_records,   # use the 20% subset for speed
        tokenizer=tokenizer,
        device=device
    )
    '''


    # Build training examples
    train_examples = build_retriever_examples(train_records)
    random.shuffle(train_examples)
    print(f"Total training pairs: {len(train_examples)}")

    # DataLoader
    train_loader = DataLoader(
        train_examples,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=model.smart_batching_collate
    )
    loss_fn = losses.MultipleNegativesRankingLoss(model)

    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    total_steps = EPOCHS * len(train_loader)
    warmup_steps = max(1, int(WARMUP_RATIO * total_steps))
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    global_step = 0
    best_avg_recall = -1.0

    # Training
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0.0

        for step, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")):
            features, labels = batch
            features = [
                {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in feat.items()}
                for feat in features
            ]

            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(features, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_NORM)
            optimizer.step()
            scheduler.step()

            epoch_loss += float(loss.item())
            writer.add_scalar("Loss/Batch", float(loss.item()), global_step)
            global_step += 1

            # Quick validation
            if (step + 1) % VALIDATE_EVERY_N_SEGMENTS == 0:
                model.eval()
                with torch.no_grad():
                    quick_recall = evaluate_candidate_recall(model, quick_val_records, tokenizer, device=device)
                print(f"[Quick Candidate Recall @  {CANDIDATE_CHUNK_DEPTH}] Avg Recall={quick_recall:.3f}")
                model.train()

        avg_loss = epoch_loss / max(1, len(train_loader))
        print(f"Epoch {epoch+1} Average Loss: {avg_loss:.4f}")


        # Full validation
        model.eval()
        with torch.no_grad():
            full_recall = evaluate_candidate_recall(
                model, val_records, tokenizer, device=device
            )
        print(f"[Full Candidate Recall @ Epoch {epoch+1}] Avg Recall={full_recall:.3f}")

        # Save checkpoint for this epoch (under OUTPUT_DIR)
        epoch_ckpt_dir = f"{OUTPUT_DIR}/epoch_{epoch+1}"
        model.save(epoch_ckpt_dir)
        print(f"Checkpoint for epoch {epoch+1} saved to {epoch_ckpt_dir}")


    writer.close()
    print("Training complete.")

if __name__ == "__main__":
    main()
