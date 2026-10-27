#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json, random, itertools, torch
from torch.utils.data import DataLoader
from sentence_transformers import CrossEncoder, InputExample
from torch import nn
from tqdm import tqdm
from data_util import *
from two_stage_pipeline import prepare_stage2_input_from_val, rerank_candidates,compute_metrics_from_reranked

import pdb

# ---------- Config ----------

OUTPUT_DIR = "checkpoints/finetuned_cross_encoder"

SEED = 42

EPOCHS = 3
LR = 5e-5
BATCH_SIZE = 64
WARMUP_STEPS = 500
VAL_RATIO = 0.05


def load_pairwise_examples(path):
    examples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            examples.append(
                InputExample(texts=[item["query"], item["pos"], item["neg"]], label=item["label"])
            )
    return examples


def forward_pass(model, pairs):
    """Forward pass for a list of query-document pairs"""
    tokenizer = model.tokenizer
    # Tokenizer automatically adds [CLS], [SEP] when given pairs
    inputs = tokenizer(
        pairs,
        padding=True,
        truncation=True,
        return_tensors="pt",
        max_length=512
    ).to(model.device)
    logits = model.model(**inputs).logits.squeeze(-1)
    return logits


# ---------- Build Pairwise Dataset ----------
def build_pairwise_examples(records, max_pairs_per_query=50, max_neg_per_pos=5):
    examples = []
    total_skipped = 0

    for rec in tqdm(records, desc="Building pairwise examples"):
        content = rec["messages"][0]["content"]
        q = extract_question(content)
        chunks = extract_chunks_as_strings(content)

        qrel = {int(k): int(v) for k, v in rec["qrel"].items()}
        positives = [i for i, v in qrel.items() if v > 0 and i < len(chunks)]
        negatives = [i for i, v in qrel.items() if v == 0 and i < len(chunks)]

        if not positives or not negatives:
            total_skipped += 1
            continue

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


# ---------- Custom Margin Ranking Loss ----------
class PairwiseMarginLoss(nn.Module):
    def __init__(self, model, margin=1.0):
        super().__init__()
        self.model = model
        self.loss_fn = nn.MarginRankingLoss(margin=margin)

    def forward(self, queries, pos_docs, neg_docs):
        # Create pairs: [[query, pos_doc], [query, pos_doc], ...]
        pos_pairs = [[q, p] for q, p in zip(queries, pos_docs)]
        neg_pairs = [[q, n] for q, n in zip(queries, neg_docs)]
        
        # Forward pass - tokenizer automatically adds [CLS], [SEP]
        pos_scores = forward_pass(self.model, pos_pairs)
        neg_scores = forward_pass(self.model, neg_pairs)
        
        # y=1 means pos_scores should rank higher than neg_scores
        y = torch.ones_like(pos_scores)
        return self.loss_fn(pos_scores, neg_scores, y)


# ---------- Train Cross-Encoder ----------
from sentence_transformers import CrossEncoder

def train_cross_encoder():
    set_seed(SEED)


    # Initialize model
    model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", num_labels=1)
    
    
    # Load training and validation data
    train_records = load_jsonl("chunk_ranking_train.jsonl")
    val_records   = load_jsonl("chunk_ranking_val.jsonl")
    print(f"Train: {len(train_records)} | Val: {len(val_records)}")
  
    # Build pairwise examples
    print("Building pairwise examples...")
    pairwise_examples = build_pairwise_examples(train_records)
    with open("pairwise_examples.jsonl", "w", encoding="utf-8") as f:
        for ex in pairwise_examples:
            f.write(json.dumps({
                "query": ex.texts[0],
                "pos": ex.texts[1],
                "neg": ex.texts[2],
                "label": ex.label
            }) + "\n")

    # Load cached examples
    
    pairwise_examples = load_pairwise_examples("pairwise_examples.jsonl")

    # DataLoader
    train_loader = DataLoader(
        pairwise_examples,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=True,
        collate_fn=pairwise_collate
    )

    # Optimizer and loss
    loss_fn = PairwiseMarginLoss(model, margin=1.0)
    optimizer = torch.optim.AdamW(model.model.parameters(), lr=LR)
    model.model.to("cuda")
    model.model.train()

    # Training loop
    best_mapk = -1.0
    best_epoch = -1
    
    for epoch in range(EPOCHS):
        total_loss = 0.0
        model.model.train()
    
        for queries, pos_docs, neg_docs in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            optimizer.zero_grad()
            loss = loss_fn(queries, pos_docs, neg_docs)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
    
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1} | Avg Loss: {avg_loss:.4f}")
    
        # ---------- Stage 2 Validation ----------
        print("Running Stage 2 validation...")
        model.model.eval()
        val_stage2 = prepare_stage2_input_from_val(val_records)
        reranked_results = rerank_candidates(val_stage2, model, k=5, batch_size=32)

        mapk, acc1, mrrk, ndcgk = compute_metrics_from_reranked(reranked_results, k=5)
        print(
            f"[Val @ Epoch {epoch+1}] MAP@5: {mapk:.4f} | Acc@1: {acc1:.4f} | "
            f"MRR@5: {mrrk:.4f} | nDCG@5: {ndcgk:.4f}"
        )
    
        # Save model if MAP@5 improves
        if mapk > best_mapk:
            best_mapk = mapk
            best_epoch = epoch + 1
            model.save(OUTPUT_DIR)
            print(f"New best model saved (Epoch {best_epoch}, MAP@5={best_mapk:.4f})")
        
            # Save reranked results for debugging
            with open("val_reranked_results.jsonl", "w", encoding="utf-8") as f:
                for rec in reranked_results:
                    f.write(json.dumps(rec) + "\n")
            print("Best reranked results saved to val_reranked_results.jsonl")
        
            
    print(f"Training complete. Best model from Epoch {best_epoch} with MAP@5={best_mapk:.4f}")




if __name__ == "__main__":
    train_cross_encoder()