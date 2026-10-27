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



# ---------- Global Config ----------

OUTPUT_DIR = "checkpoints/finetuned_reranker_oct18_v3"
FINETUNED_RETRIEVER = "checkpoints/retriever_finetuned_ep2_recall0.875_top80/epoch_2"
# Global path to your fine-tuned reranker
FINETUNED_RERANKER_PATH = "checkpoints/finetuned_reranker_oct18/epoch_1"

TRAIN_DATA_PATH = "chunk_ranking_train.jsonl"
VAL_DATA_PATH = "chunk_ranking_val.jsonl"
CANDIDATE_DEPTH = 120

SEED = 42
EPOCHS = 5
LR = 2e-5
BATCH_SIZE = 64
WARMUP_STEPS = 100
VALIDATE_SEGMENTS = 10
MAX_SEQ_LEN = 400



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



# ---------- Build Pairwise Dataset (default 1>0) ----------
def build_pairwise_examples(records, max_pairs_per_query=50, max_neg_per_pos=5, max_chunks=80):
    examples = []
    total_skipped = 0
    
    for rec in tqdm(records, desc="Building pairwise examples", file=sys.__stdout__):
        content = rec["messages"][0]["content"]
        q = extract_question(content)
        chunks = extract_chunks_as_strings(content)

        chunks = chunks[:max_chunks]
        qrel = {int(k): int(v) for k, v in rec["qrel"].items()}
        positives = [i for i, v in qrel.items() if v > 0 and i < len(chunks)]
        negatives = [i for i, v in qrel.items() if v == 0 and i < len(chunks)]

        if not positives or not negatives:
            total_skipped += 1
            continue

        if len(negatives) > max_neg_per_pos * len(positives):
            negatives = random.sample(negatives, max_neg_per_pos * len(positives))
            #negatives = negatives[:max_neg_per_pos * len(positives)]
            

        pairs_for_this_query = []
        for pos_idx in positives:
            for neg_idx in negatives:
                pairs_for_this_query.append(
                    InputExample(texts=[q, chunks[pos_idx], chunks[neg_idx]], label=1.0)
                )

        if len(pairs_for_this_query) > max_pairs_per_query:
            pairs_for_this_query = random.sample(pairs_for_this_query, max_pairs_per_query)
        examples.extend(pairs_for_this_query)

    print(f"Finished building pairwise examples.")
    print(f"Total queries processed: {len(records)}")
    print(f"Queries skipped (no pos/neg): {total_skipped}")
    print(f"Total pairwise examples generated: {len(examples)}")
    return examples


'''
# ============================================================
# Reserved Alternative Version (biased 2 > 1 > 0 pairing)
# ============================================================

# ---------- Build Pairwise Dataset (biased 2>1>0) ----------
# ---------- Build Pairwise Dataset (biased 2>1>0) ----------
def build_pairwise_examples(records, max_pairs_per_query=80, max_neg_per_pos=5, max_chunks=40):
    examples = []
    total_skipped = 0
    
    for rec in tqdm(records, desc="Building pairwise examples", file=sys.__stdout__):
        content = rec["messages"][0]["content"]
        q = extract_question(content)
        chunks = extract_chunks_as_strings(content)

        chunks_max = chunks[:max_chunks]

        qrel = {int(k): int(v) for k, v in rec["qrel"].items()}
        
        # Separate by label level
        label2 = [i for i, v in qrel.items() if v == 2 and i < len(chunks)]
        label1 = [i for i, v in qrel.items() if v == 1 and i < len(chunks)]
        label0 = [i for i, v in qrel.items() if v == 0 and i < len(chunks_max)]
        
        positives = label2 + label1  # Keep all positives

        if not positives or not label0:
            total_skipped += 1
            continue

        pairs_for_this_query = []
        
        # Priority 1: Label 2 > Label 1 pairs
        if label2 and label1:
            for l2 in label2:
                for l1 in label1:
                    pairs_for_this_query.append(
                        InputExample(texts=[q, chunks[l2], chunks[l1]], label=1.0)
                    )
        
        # Priority 2: Positives > Negatives
        for pos_idx in positives:
            # Sample at most max_neg_per_pos negatives for this positive
            neg_sample = random.sample(label0, min(max_neg_per_pos, len(label0)))
            for neg_idx in neg_sample:
                pairs_for_this_query.append(
                    InputExample(texts=[q, chunks[pos_idx], chunks[neg_idx]], label=1.0)
                )

        # Limit total pairs per query if needed
        if len(pairs_for_this_query) > max_pairs_per_query:
            pairs_for_this_query = random.sample(pairs_for_this_query, max_pairs_per_query)
        examples.extend(pairs_for_this_query)

    print(f"Finished building pairwise examples.")
    print(f"Total queries processed: {len(records)}")
    print(f"Queries skipped (no pos/neg): {total_skipped}")
    print(f"Total pairwise examples generated: {len(examples)}")
    return examples

# ============================================================
'''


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



# ---------- Training Loop ----------
def train_cross_encoder():
    set_seed(SEED)
    writer = SummaryWriter(log_dir="runs/finetune_reranker_oct18_v3")

    # Initialize model
    #model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", num_labels=1)
    model = CrossEncoder(FINETUNED_RERANKER_PATH, num_labels=1)
    model.model.to("cuda")

    # Load data
    train_records = load_jsonl(TRAIN_DATA_PATH)
    val_records = load_jsonl(VAL_DATA_PATH)
    print(f"Train: {len(train_records)} | Val: {len(val_records)}")

    # Optimizer and loss
    loss_fn = PairwiseMarginLoss(model, margin=1.0)
    optimizer = torch.optim.AdamW(model.model.parameters(), lr=LR)

    # Validation pool (precompute once)
    print("Precomputing validation candidate pool...")
    val_pool = stage1_candidates_dense_only(
        val_records,
        pretrained_biencoder_name=FINETUNED_RETRIEVER,
        candidate_chunk_depth=CANDIDATE_DEPTH
    )

    # Estimate total steps for scheduler
    estimated_pairs_per_epoch = len(train_records) * 50  # max_pairs_per_query
    total_steps = math.ceil(estimated_pairs_per_epoch / BATCH_SIZE) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=WARMUP_STEPS,
        num_training_steps=total_steps
    )

    # ---------- Training Loop ----------
    for epoch in range(EPOCHS):
        print(f"\n===== Epoch {epoch+1}/{EPOCHS} =====")

        # Build pairwise examples dynamically
        pairwise_examples = build_pairwise_examples(
            train_records,
            max_pairs_per_query=50,
            max_neg_per_pos=5,
            max_chunks=80
        )

        # Create DataLoader for this epoch
        train_loader = DataLoader(
            pairwise_examples,
            batch_size=BATCH_SIZE,
            shuffle=True,
            drop_last=True,
            collate_fn=pairwise_collate
        )

        model.model.train()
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

        # Full validation at end of epoch
        model.model.eval()
        reranked_results = rerank_candidates(val_pool, model, k=5, batch_size=32)
        mapk, acc1, mrrk, ndcgk = compute_metrics_from_reranked(reranked_results, k=5)
        print(
            f"[Val @ Epoch {epoch+1}] MAP@5: {mapk:.4f} | Acc@1: {acc1:.4f} | "
            f"MRR@5: {mrrk:.4f} | nDCG@5: {ndcgk:.4f}"
        )
        writer.add_scalar("Val/MAP@5", mapk, epoch)
        writer.add_scalar("Val/Acc@1", acc1, epoch)
        writer.add_scalar("Val/MRR@5", mrrk, epoch)
        writer.add_scalar("Val/nDCG@5", ndcgk, epoch)

        # Save checkpoint
        epoch_dir = f"{OUTPUT_DIR}/epoch_{epoch+1}"
        model.save(epoch_dir)
        print(f"Checkpoint saved: {epoch_dir}")

    writer.close()
    print("Training complete.")


if __name__ == "__main__":
    train_cross_encoder()



if __name__ == "__main__":
    train_cross_encoder()
