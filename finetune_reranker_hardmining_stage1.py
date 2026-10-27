#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# adding  label2 and label1 as postive and negative pairs, warmup, and max seq length = 400

import json, random, torch, os, sys
import numpy as np
from typing import List, Dict, Any
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from sentence_transformers import CrossEncoder, SentenceTransformer, InputExample, util
from torch import nn
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from data_util import *
from two_stage_pipeline import rerank_candidates, compute_metrics_from_reranked

import pdb


# ---------- Global Config ----------

OUTPUT_DIR = "checkpoints/finetuned_reranker_hardmining_stage1_last_one"
FINETUNED_RETRIEVER = "checkpoints/retriever_finetuned_ep2_recall0.875_top80/epoch_2"
# Global path to your fine-tuned reranker
FINETUNED_RERANKER_PATH = "checkpoints/finetuned_reranker_hardmining/epoch_3"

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

HARD_NEG_PCT = 90  # hard negative threshold percentile


# ---------- Setup Logging ----------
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

log_file = open(log_file_path, "w")
sys.stdout = sys.stderr = Tee(sys.stdout, log_file)

print(f"Logging all prints to {log_file_path}")



# ---------- Utilities ----------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)



def load_pairwise_examples(path: str) -> list[InputExample]:
    examples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            examples.append(
                InputExample(
                    texts=[item["query"], item["positive"], item["negative"]],
                    label=float(item["label"])
                )
            )
    return examples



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





# ---------- Stage-1 Dense Candidate Generator ----------
def stage1_candidates_dense_only(
    records: List[Dict[str, Any]],
    pretrained_biencoder_name: str,
    candidate_chunk_depth: int = 120,
    batch_size: int = 128,
    max_seq_len: int = 400
) -> List[Dict[str, Any]]:
    dense_model = SentenceTransformer(pretrained_biencoder_name)
    dense_model.max_seq_length = max_seq_len
    device = dense_model.device
    tokenizer = AutoTokenizer.from_pretrained(dense_model[0].auto_model.config._name_or_path)
    pool: List[Dict[str, Any]] = []
    for i, ex in enumerate(tqdm(records, desc="Stage 1: Dense Retrieval", file=sys.__stdout__)):
        sample_id = ex.get("_id") or ex.get("uuid") or ex.get("id") or f"sample_{i}"
        content = ex["messages"][0]["content"]
        query = extract_question(content)
        chunks = extract_chunks_as_strings(content)
        qrel = {int(k): int(v) for k, v in ex.get("qrel", {}).items()}
        if not query or not chunks:
            continue
        embs = dense_model.encode([query] + chunks, convert_to_tensor=True,
                                  show_progress_bar=False, device=device, batch_size=batch_size)
        q_emb, chunk_embs = embs[0], embs[1:]
        dense_scores_all = util.cos_sim(q_emb, chunk_embs)[0].cpu().numpy()
        ranked_indices = np.argsort(-dense_scores_all)[:candidate_chunk_depth]
        candidates = [chunks[i] for i in ranked_indices]
        original_chunk_indices = [int(i) for i in ranked_indices]
        pool.append({
            "uuid": sample_id,
            "query": query,
            "candidates": candidates,
            "original_chunk_indices": original_chunk_indices,
            "candidate_indices": list(range(len(candidates))),
            "qrel": qrel
        })
    return pool
    '''



# ---------- Stage-1 Dense Candidate Generator with Sub-chunk Max Score ----------
def stage1_candidates_dense_only(
    records: list,
    pretrained_biencoder_name: str,
    candidate_chunk_depth: int = 120,
    batch_size: int = 128,
    max_seq_len: int = 400,
    overlap: int = 50,
    max_subchunks_per_chunk: int = 1,
    device: str = "cuda"
) -> list[dict]:
    """
    Stage 1 candidate generator: splits chunks into sub-chunks, scores with dense model,
    then selects top sub-chunks per chunk and top chunks overall.
    """
    from transformers import AutoTokenizer
    from collections import defaultdict

    dense_model = SentenceTransformer(pretrained_biencoder_name)
    dense_model.max_seq_length = max_seq_len
    device = device or dense_model.device
    tokenizer = AutoTokenizer.from_pretrained(dense_model[0].auto_model.config._name_or_path)

    pool = []

    for i, ex in enumerate(tqdm(records, desc="Stage 1: Dense Retrieval", file=sys.__stdout__)):
        sample_id = ex.get("_id") or ex.get("uuid") or ex.get("id") or f"sample_{i}"
        content = ex["messages"][0]["content"]
        query = extract_question(content)
        chunks = extract_chunks_as_strings(content)
        qrel = {int(k): int(v) for k, v in ex.get("qrel", {}).items()}

        if not query or not chunks:
            continue

        # --- Split chunks into sub-chunks ---
        subchunks, subchunk_to_chunk = [], []
        for chunk_idx, chunk in enumerate(chunks):
            pieces = chunk_text(chunk, tokenizer, max_len=max_seq_len, overlap=overlap)
            subchunks.extend(pieces)
            subchunk_to_chunk.extend([chunk_idx] * len(pieces))

        if not subchunks:
            continue

        # --- Encode query + sub-chunks ---
        embs = dense_model.encode([query] + subchunks, convert_to_tensor=True,
                                  show_progress_bar=False, device=device, batch_size=batch_size)
        q_emb, subchunk_embs = embs[0], embs[1:]
        dense_scores = util.cos_sim(q_emb, subchunk_embs)[0].cpu().numpy()

        # --- Collapse to chunks: keep top sub-chunks per chunk ---
        chunk_scores = defaultdict(list)
        for idx, score in enumerate(dense_scores):
            chunk_id = subchunk_to_chunk[idx]
            chunk_scores[chunk_id].append((idx, score))

        # Select top subchunks per chunk
        collapsed_chunks = {}
        for chunk_id, scores in chunk_scores.items():
            # Sort descending by score
            scores.sort(key=lambda x: x[1], reverse=True)
            # Take top N subchunks per chunk
            collapsed_chunks[chunk_id] = scores[:max_subchunks_per_chunk]

        # --- Select top chunks based on their best subchunk score ---
        top_chunks = sorted(
            collapsed_chunks.items(),
            key=lambda x: x[1][0][1],  # best subchunk score
            reverse=True
        )[:candidate_chunk_depth]

        # Prepare final candidate list
        candidates, original_chunk_indices, candidate_indices = [], [], []
        for idx, (chunk_id, sub_scores) in enumerate(top_chunks):
            for sub_idx, _ in sub_scores:
                candidates.append(subchunks[sub_idx])
                original_chunk_indices.append(chunk_id)
                candidate_indices.append(idx)  # candidate order

        pool.append({
            "uuid": sample_id,
            "query": query,
            "candidates": candidates,
            "original_chunk_indices": original_chunk_indices,
            "candidate_indices": candidate_indices,
            "qrel": qrel
        })

    return pool
'''
# ---------- Mine Hard Negatives (Stage 2, using stage 1 candidates) ----------
def mine_hard_negatives_stage2(candidate_pool: list, model, threshold_percentile=75):
    """
    candidate_pool: List of dicts from stage1_candidates_dense_only or hybrid stage1
        Each dict must have keys: 'uuid', 'query', 'candidates', 'original_chunk_indices', 'qrel'
    model: CrossEncoder or other scoring model
    threshold_percentile: percentile of scores to consider as hard negatives
    """
    hard_negatives = {}

    for rec in tqdm(candidate_pool, desc="Mining stage 2 hard negatives", file=sys.__stdout__):
        query = rec["query"]
        chunks = rec["candidates"]
        qrel = rec["qrel"]
        sample_id = rec.get("uuid") or f"sample_{len(hard_negatives)}"

        # Identify candidate indices that are negatives
        negative_indices = [i for i, idx in enumerate(rec["original_chunk_indices"]) if qrel.get(idx, 0) == 0]
        if not negative_indices:
            continue

        # Build input pairs for scoring: [query, candidate_chunk]
        pairs = [[query, chunks[i]] for i in negative_indices]

        # Get model scores
        scores = model.predict(pairs, batch_size=32)

        # Determine threshold
        thresh = np.percentile(scores, threshold_percentile)

        # Select hard negatives
        hard_negs = [rec["original_chunk_indices"][i] for i, score in zip(negative_indices, scores) if score > thresh]
        if hard_negs:
            hard_negatives[sample_id] = hard_negs

    print(f"\nStage 2 mining complete:")
    print(f"Found hard negatives in {len(hard_negatives)}/{len(candidate_pool)} queries")
    return hard_negatives


# ---------- Build Pairwise Dataset from Stage 1 Candidate Pool ----------
def build_pairwise_examples_from_candidates(candidate_pool, max_pairs_per_query=50, max_neg_per_pos=5):
    """
    Build pairwise examples using a precomputed candidate pool (Stage 1 or hybrid).

    Args:
        candidate_pool: list of dicts with keys: 'uuid', 'query', 'candidates', 'original_chunk_indices', 'qrel'
        max_pairs_per_query: max total pairs per query
        max_neg_per_pos: max negatives per positive

    Returns:
        list of InputExample
    """
    examples = []
    total_skipped = 0

    for rec in tqdm(candidate_pool, desc="Building pairwise examples from candidates", file=sys.__stdout__):
        q = rec["query"]
        candidates = rec["candidates"]
        orig_indices = rec["original_chunk_indices"]
        qrel = rec["qrel"]

        positives = [i for i, orig_idx in enumerate(orig_indices) if qrel.get(orig_idx, 0) > 0]
        negatives = [i for i, orig_idx in enumerate(orig_indices) if qrel.get(orig_idx, 0) == 0]

        if not positives or not negatives:
            total_skipped += 1
            continue

        # Limit negatives per positive
        if len(negatives) > max_neg_per_pos * len(positives):
            negatives = random.sample(negatives, max_neg_per_pos * len(positives))

        pairs_for_query = []
        for pos_idx in positives:
            for neg_idx in negatives:
                pairs_for_query.append(
                    InputExample(texts=[q, candidates[pos_idx], candidates[neg_idx]], label=1.0)
                )

        # Limit total pairs
        if len(pairs_for_query) > max_pairs_per_query:
            pairs_for_query = random.sample(pairs_for_query, max_pairs_per_query)

        examples.extend(pairs_for_query)

    print(f"\nFinished building pairwise examples from candidate pool.")
    print(f"Total queries processed: {len(candidate_pool)}")
    print(f"Queries skipped (no pos/neg): {total_skipped}")
    print(f"Total pairwise examples generated: {len(examples)}")
    return examples



# ---------- Build Pairwise Examples from Stage 1 Candidates ----------
def build_pairwise_examples_with_hard_negs_from_candidates(
    candidate_pool,
    hard_negatives_dict,
    max_pairs_per_query=50,
    hard_ratio=0.50
):
    """
    Build pairs: Positive > Hard negative / Easy negative
    from a Stage 1 candidate pool.
    """
    examples = []
    skipped = 0
    
    for rec in tqdm(candidate_pool, desc="Building pairs from candidates", file=sys.__stdout__):
        q = rec["query"]
        candidates = rec["candidates"]
        orig_indices = rec["original_chunk_indices"]
        qrel = rec["qrel"]

        # Positives / Negatives
        positives = [i for i, idx in enumerate(orig_indices) if qrel.get(idx, 0) > 0]
        negatives = [i for i, idx in enumerate(orig_indices) if qrel.get(idx, 0) == 0]

        if not positives or not negatives:
            skipped += 1
            continue

        # Map hard negatives to candidate indices
        sample_id = rec.get("uuid")
        hard_negs_orig = hard_negatives_dict.get(sample_id, [])
        hard_negs = [i for i, idx in enumerate(orig_indices) if idx in hard_negs_orig and i in negatives]
        easy_negs = [i for i in negatives if i not in hard_negs]

        hard_pairs, easy_pairs = [], []

        # Create pairs
        for pos_idx in positives:
            for hard_idx in hard_negs:
                hard_pairs.append(InputExample(texts=[q, candidates[pos_idx], candidates[hard_idx]], label=1.0))
            for easy_idx in easy_negs:
                easy_pairs.append(InputExample(texts=[q, candidates[pos_idx], candidates[easy_idx]], label=1.0))

        # Sample per hard_ratio
        n_hard = int(max_pairs_per_query * hard_ratio)
        n_easy = max_pairs_per_query - n_hard
        examples.extend(random.sample(hard_pairs, min(len(hard_pairs), n_hard)))
        examples.extend(random.sample(easy_pairs, min(len(easy_pairs), n_easy)))

    print(f"\nPair building complete:")
    print(f"Processed: {len(candidate_pool)}, Skipped: {skipped}, Pairs: {len(examples)}")
    return examples




# ---------- Collate Function ----------
def pairwise_collate(batch):
    queries, pos_docs, neg_docs = [], [], []
    for ex in batch:
        queries.append(ex.texts[0])
        pos_docs.append(ex.texts[1])
        neg_docs.append(ex.texts[2])
    return queries, pos_docs, neg_docs



# ---------- Margin Ranking Loss ----------
class PairwiseMarginLoss(nn.Module):
    def __init__(self, model, margin=1.0):
        super().__init__()
        self.model = model
        self.loss_fn = nn.MarginRankingLoss(margin=margin)

    def forward(self, queries, pos_docs, neg_docs):
        pos_pairs = [[q, p] for q, p in zip(queries, pos_docs)]
        neg_pairs = [[q, n] for q, n in zip(queries, neg_docs)]
        pos_scores = forward_pass(self.model, pos_pairs)
        neg_scores = forward_pass(self.model, neg_pairs)
        y = torch.ones_like(pos_scores)
        return self.loss_fn(pos_scores, neg_scores, y)



# ---------- Training Loop with Precomputed Stage 1 & Stage 2 ----------
# ---------- Training Loop with Precomputed Stage 1 & Stage 2 ----------
def train_cross_encoder_with_hard_negatives():
    set_seed(SEED)
    writer = SummaryWriter(log_dir="runs/finetune_reranker_hardmining")

    # Initialize model
    model = CrossEncoder(FINETUNED_RERANKER_PATH, num_labels=1)
    model.model.to("cuda")

    # Load raw data
    train_records = load_jsonl(TRAIN_DATA_PATH)
    val_records = load_jsonl(VAL_DATA_PATH)
    train_records = random.sample(train_records, len(train_records) // 10)
    #val_records = random.sample(val_records, len(val_records) // 20)
    print(f"Train: {len(train_records)} | Val: {len(val_records)}")

    # Optimizer and loss
    loss_fn = PairwiseMarginLoss(model, margin=1.0)
    optimizer = torch.optim.AdamW(model.model.parameters(), lr=LR)

    # --- File paths ---
    train_pool_file = os.path.join(OUTPUT_DIR, "train_pool_stage1.json")
    val_pool_file = os.path.join(OUTPUT_DIR, "val_pool_stage1.json")
    hard_neg_file = os.path.join(OUTPUT_DIR, f"hard_neg_stage2_p{HARD_NEG_PCT}.json")

    # --- Load / Precompute Stage 1 train candidate pool ---
    if os.path.exists(train_pool_file):
        with open(train_pool_file, "r", encoding="utf-8") as f:
            train_pool = json.load(f)
        print(f"Loaded Stage 1 train candidate pool from {train_pool_file}")
    else:
        print("Creating Stage 1 train candidate pool...")
        train_pool = stage1_candidates_dense_only(
            train_records,
            pretrained_biencoder_name=FINETUNED_RETRIEVER,
            candidate_chunk_depth=CANDIDATE_DEPTH
        )
        with open(train_pool_file, "w", encoding="utf-8") as f:
            json.dump(train_pool, f)
        print(f"Saved Stage 1 train candidate pool to {train_pool_file}")

    # --- Load / Precompute Stage 1 val candidate pool ---
    if os.path.exists(val_pool_file):
        with open(val_pool_file, "r", encoding="utf-8") as f:
            val_pool = json.load(f)
        print(f"Loaded Stage 1 val candidate pool from {val_pool_file}")
    else:
        print("Creating Stage 1 val candidate pool...")
        val_pool = stage1_candidates_dense_only(
            val_records,
            pretrained_biencoder_name=FINETUNED_RETRIEVER,
            candidate_chunk_depth=CANDIDATE_DEPTH
        )
        with open(val_pool_file, "w", encoding="utf-8") as f:
            json.dump(val_pool, f)
        print(f"Saved Stage 1 val candidate pool to {val_pool_file}")

    # --- Load / Precompute Stage 2 hard negatives (optional) ---
    if os.path.exists(hard_neg_file):
        with open(hard_neg_file, "r", encoding="utf-8") as f:
            hard_negatives = json.load(f)
        print(f"Loaded Stage 2 hard negatives from {hard_neg_file}")
    else:
        print(f"Mining Stage 2 hard negatives (pct={HARD_NEG_PCT})...")
        hard_negatives = mine_hard_negatives_stage2(candidate_pool=train_pool, model=model, threshold_percentile=HARD_NEG_PCT)
        with open(hard_neg_file, "w", encoding="utf-8") as f:
            json.dump(hard_negatives, f)
        print(f"Saved Stage 2 hard negatives to {hard_neg_file}")

    # ---------- Epoch Loop ----------
    for epoch in range(EPOCHS):
        print(f"\n===== Epoch {epoch+1}/{EPOCHS} =====")
        model.model.train()

        '''
        # Build pairwise examples from Stage 1 candidate pool
        print(f"\nBuilding pairwise examples from Stage 1 candidate pool (epoch {epoch+1})...")
        pairwise_examples = build_pairwise_examples_from_candidates(
            candidate_pool=train_pool,
            max_pairs_per_query=50,
            max_neg_per_pos=5
        )
        print(f"Total pairwise examples for this epoch: {len(pairwise_examples)}")
        '''
        
        # Optional: Build with hard negatives (commented for now)
        print(f"\nBuilding pairwise examples with Stage 2 hard negatives (epoch {epoch+1})...")
        pairwise_examples = build_pairwise_examples_with_hard_negs_from_candidates(
             train_pool,
             hard_negatives,
             max_pairs_per_query=50,
             hard_ratio=0.25
         )
        print(f"Total pairwise examples with hard negatives: {len(pairwise_examples)}")

        # DataLoader
        train_loader = DataLoader(
            pairwise_examples,
            batch_size=BATCH_SIZE,
            shuffle=True,
            drop_last=True,
            collate_fn=pairwise_collate
        )

        # Scheduler
        total_steps_this_epoch = math.ceil(len(pairwise_examples) / BATCH_SIZE)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=WARMUP_STEPS,
            num_training_steps=total_steps_this_epoch
        )

        # Training
        total_loss = 0.0
        for step, (queries, pos_docs, neg_docs) in enumerate(
            tqdm(train_loader, desc="Training", file=sys.__stdout__)
        ):
            optimizer.zero_grad()
            loss = loss_fn(queries, pos_docs, neg_docs)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

            # Quick validation mid-epoch
            if step != 0 and step % max(1, len(train_loader) // VALIDATE_SEGMENTS) == 0:
                model.model.eval()
                reranked_results = rerank_candidates(val_pool, model, k=5, batch_size=32)
                mapk, acc1, mrrk, ndcgk = compute_metrics_from_reranked(reranked_results, k=5)
                print(
                    f"[Val @ Epoch {epoch+1} | Step {step}] "
                    f"MAP@5: {mapk:.4f} | Acc@1: {acc1:.4f} | "
                    f"MRR@5: {mrrk:.4f} | nDCG@5: {ndcgk:.4f}"
                )
                model.model.train()

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1} | Avg Loss: {avg_loss:.4f}")
        writer.add_scalar("Loss/train", avg_loss, epoch)

        # Full validation at epoch end
        model.model.eval()
        reranked_results = rerank_candidates(val_pool, model, k=5, batch_size=32)
        mapk, acc1, mrrk, ndcgk = compute_metrics_from_reranked(reranked_results, k=5)
        print(
            f"\n{'='*60}"
            f"\n[Val @ Epoch {epoch+1}] "
            f"MAP@5: {mapk:.4f} | Acc@1: {acc1:.4f} | "
            f"MRR@5: {mrrk:.4f} | nDCG@5: {ndcgk:.4f}"
            f"\n{'='*60}"
        )
        writer.add_scalar("Val/MAP@5", mapk, epoch)
        writer.add_scalar("Val/Acc@1", acc1, epoch)
        writer.add_scalar("Val/MRR@5", mrrk, epoch)
        writer.add_scalar("Val/nDCG@5", ndcgk, epoch)

        # Save checkpoint
        epoch_dir = f"{OUTPUT_DIR}/epoch_{epoch+1}"
        model.save(epoch_dir)
        print(f"Checkpoint saved: {epoch_dir}\n")

    writer.close()
    print("Training complete.")


if __name__ == "__main__":
    train_cross_encoder_with_hard_negatives()