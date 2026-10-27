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

OUTPUT_DIR = "checkpoints/finetuned_reranker_hardmining_90_oct20"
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

HARD_NEG_PCT = 75  # hard negative threshold percentile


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




# ---------- Mine Hard Negatives ----------
def mine_hard_negatives_for_map(train_records, model, threshold_percentile=75):
    hard_negatives = {}
    
    for rec in tqdm(train_records, desc="Mining hard negatives", file=sys.__stdout__):
        content = rec["messages"][0]["content"]
        q = extract_question(content)
        chunks = extract_chunks_as_strings(content)
        qrel = {int(k): int(v) for k, v in rec["qrel"].items()}
        
        if not q or not chunks:
            continue
        
        # Get sample_id
        sample_id = rec.get("_id") or rec.get("uuid") or rec.get("id") or f"sample_{len(hard_negatives)}"
        
        # Only score chunks that have labels
        labeled_indices = list(qrel.keys())
        pairs = [[q, chunks[i]] for i in labeled_indices if i < len(chunks)]
        
        if not pairs:
            continue
        
        scores = model.predict(pairs, batch_size=32)
        
        # Mine from labeled chunks only
        threshold = np.percentile(scores, threshold_percentile)
        hard_negs = []
        for idx, score in zip(labeled_indices, scores):
            if idx < len(chunks) and qrel.get(idx, 0) == 0 and score > threshold:
                hard_negs.append(idx)
        
        if hard_negs:
            hard_negatives[sample_id] = hard_negs

    print(f"\nMining complete:")
    print(f"Found hard negatives in {len(hard_negatives)}/{len(train_records)} queries")
    
    return hard_negatives

'''
def build_pairwise_examples_with_hard_negs(records, hard_negatives_dict, max_pairs_per_query=50):
    """
    Build training pairs prioritizing:
    1. Positive > Hard negative (critical mistakes)
    2. Positive > Easy negative
    """
    examples = []
    total_skipped = 0
    
    for rec in tqdm(records, desc="Building pairs with hard negatives", file=sys.__stdout__):
        content = rec["messages"][0]["content"]
        q = extract_question(content)
        chunks = extract_chunks_as_strings(content)  # NO max_chunks limit
        qrel = {int(k): int(v) for k, v in rec["qrel"].items()}
        
        positives = [i for i, v in qrel.items() if v > 0 and i < len(chunks)]
        negatives = [i for i, v in qrel.items() if v == 0 and i < len(chunks)]
        
        if not positives or not negatives:
            total_skipped += 1
            continue
        
        sample_id = rec.get("_id") or rec.get("uuid") or rec.get("id")
        hard_negs = hard_negatives_dict.get(sample_id, [])
        
        # FILTER: Only keep hard negatives that are valid indices
        hard_negs = [idx for idx in hard_negs if idx < len(chunks)]
        
        easy_negs = [i for i in negatives if i not in hard_negs]
        
        pairs_for_this_query = []

        # Priority 1: Positive > Hard negative
        for pos_idx in positives:
            for hard_neg_idx in hard_negs:
                pairs_for_this_query.append(
                    InputExample(texts=[q, chunks[pos_idx], chunks[hard_neg_idx]], label=1.0)
                )
        
        # Priority 2: Positive > Easy negative
        for pos_idx in positives:
            for easy_neg_idx in easy_negs:
                pairs_for_this_query.append(
                    InputExample(texts=[q, chunks[pos_idx], chunks[easy_neg_idx]], label=1.0)
                )
        
        # Sample if over limit
        if len(pairs_for_this_query) > max_pairs_per_query:
            pairs_for_this_query = random.sample(pairs_for_this_query, max_pairs_per_query)
        
        examples.extend(pairs_for_this_query)
    
    print(f"\nPair building complete:")
    print(f"Total queries processed: {len(records)}")
    print(f"Queries skipped: {total_skipped}")
    print(f"Total pairs generated: {len(examples)}")
    return examples

'''
def build_pairwise_examples_with_hard_negs(records, hard_negatives_dict, max_pairs_per_query=50, hard_ratio=0.50):
    """
    Build training pairs prioritizing:
    1. Positive > Hard negative
    2. Positive > Easy negative

    Args:
        records: list of training records
        hard_negatives_dict: mined hard negatives
        max_pairs_per_query: max total pairs per query
        hard_ratio: fraction of pairs to be hard negatives (0.0 - 1.0)
    """
    examples = []
    total_skipped = 0
    
    for rec in tqdm(records, desc="Building pairs with hard negatives", file=sys.__stdout__):
        content = rec["messages"][0]["content"]
        q = extract_question(content)
        chunks = extract_chunks_as_strings(content)
        qrel = {int(k): int(v) for k, v in rec["qrel"].items()}
        
        positives = [i for i, v in qrel.items() if v > 0 and i < len(chunks)]
        negatives = [i for i, v in qrel.items() if v == 0 and i < len(chunks)]
        
        if not positives or not negatives:
            total_skipped += 1
            continue
        
        sample_id = rec.get("_id") or rec.get("uuid") or rec.get("id")
        hard_negs = hard_negatives_dict.get(sample_id, [])
        hard_negs = [idx for idx in hard_negs if idx < len(chunks)]
        easy_negs = [i for i in negatives if i not in hard_negs]
        
        hard_pairs, easy_pairs = [], []
        
        # Build hard and easy pairs separately
        for pos_idx in positives:
            for hard_idx in hard_negs:
                hard_pairs.append(InputExample(texts=[q, chunks[pos_idx], chunks[hard_idx]], label=1.0))
            for easy_idx in easy_negs:
                easy_pairs.append(InputExample(texts=[q, chunks[pos_idx], chunks[easy_idx]], label=1.0))
        
        # Sample controlled number of hard vs easy
        n_hard = int(max_pairs_per_query * hard_ratio)
        n_easy = max_pairs_per_query - n_hard

        sampled_hard = random.sample(hard_pairs, min(len(hard_pairs), n_hard))
        sampled_easy = random.sample(easy_pairs, min(len(easy_pairs), n_easy))

        examples.extend(sampled_hard + sampled_easy)
    
    print(f"\nPair building complete:")
    print(f"Total queries processed: {len(records)}")
    print(f"Queries skipped: {total_skipped}")
    print(f"Total pairs generated: {len(examples)}")
    return examples

# ---------- Modified Training Loop with Hard Negatives ----------
def train_cross_encoder_with_hard_negatives():
    set_seed(SEED)
    writer = SummaryWriter(log_dir="runs/finetune_reranker_hardmining")

    # Initialize model - load from previous checkpoint
    model = CrossEncoder(FINETUNED_RERANKER_PATH, num_labels=1)
    model.model.to("cuda")

    # Load data
    train_records = load_jsonl(TRAIN_DATA_PATH)
    val_records = load_jsonl(VAL_DATA_PATH)
    #train_records = random.sample(train_records, len(train_records) // 20)
    #val_records = random.sample(val_records, len(val_records) // 5)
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
 

    # ---------- Mining / Loading ----------
    hard_negatives_file = os.path.join(OUTPUT_DIR, f"hard_neg_p{HARD_NEG_PCT}.json")

    print(f"\nStep 1: Mining hard negatives (pct={HARD_NEG_PCT})...")
    hard_negatives = mine_hard_negatives_for_map(train_records, model, threshold_percentile=HARD_NEG_PCT)

    # Save mined hard negatives
    with open(hard_negatives_file, "w", encoding="utf-8") as f:
        json.dump(hard_negatives, f)
    print(f"Saved hard negatives to {hard_negatives_file}")

    '''
    if not os.path.exists(hard_negatives_file):
        print(f"\nStep 1: Mining hard negatives (pct={HARD_NEG_PCT})...")
        hard_negatives = mine_hard_negatives_for_map(
            train_records,
            model,
            threshold_percentile=HARD_NEG_PCT
        )
        with open(hard_negatives_file, "w", encoding="utf-8") as f:
            json.dump(hard_negatives, f)
    else:
        print(f"Loading pre-mined hard negatives from {hard_negatives_file}")
        with open(hard_negatives_file, "r", encoding="utf-8") as f:
            hard_negatives = json.load(f)
    '''

    
    # ---------- Training Loop ----------
    for epoch in range(EPOCHS):
        print(f"\n===== Epoch {epoch+1}/{EPOCHS} =====")

        model.model.train()

        print(f"\nStep 2: Building pairs with hard negatives...")
        pairwise_examples = build_pairwise_examples_with_hard_negs(
            train_records,
            hard_negatives,
            max_pairs_per_query=50
        ) 
   

        # Create DataLoader for this epoch
        train_loader = DataLoader(
            pairwise_examples,
            batch_size=BATCH_SIZE,
            shuffle=True,
            drop_last=True,
            collate_fn=pairwise_collate
        )

        # Estimate total steps for scheduler
        total_steps_this_epoch = math.ceil(len(pairwise_examples) / BATCH_SIZE)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=WARMUP_STEPS,
            num_training_steps=total_steps_this_epoch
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
