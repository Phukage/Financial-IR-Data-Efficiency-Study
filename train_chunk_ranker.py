import os, re, json, random, itertools
from typing import List, Dict, Any, Tuple
from math import log2

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from collections import defaultdict
from sentence_transformers import SentenceTransformer, InputExample, losses, util
from transformers import AutoTokenizer
import pdb
# =========================
# Config
# =========================
DATA_PATH   = "./chunk_ranking_kaggle_dev.jsonl"   # your JSONL file
OUTPUT_DIR  = "finetuned_chunk_ranker"
SEED        = 42
MAX_SEQ_LEN = 400
# Stage 1 (contrastive)
S1_EPOCHS   = 1
S1_BATCH    = 64
S1_LR       = 3e-5
S1_WARMUP   = 200

# Stage 2 (pairwise)
S2_EPOCHS   = 2
S2_BATCH    = 16
S2_LR       = 2e-5
S2_WARMUP   = 100

# Eval / split
VAL_RATIO       = 0.05
MAP_AT_K        = 5
POS_THRESHOLD = 1
EVAL_THRESHOLD  = 1   # count qrel >= 1 as relevant (binary) for metrics



# =========================
# Utils
# =========================
def set_seed(seed: int = SEED):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def train_val_split(items: List[Any], val_ratio: float = VAL_RATIO, seed: int = SEED) -> Tuple[List[Any], List[Any]]:
    idx = list(range(len(items)))
    rng = random.Random(seed)
    rng.shuffle(idx)
    cut = int(len(idx) * (1 - val_ratio))
    train = [items[i] for i in idx[:cut]]
    val = [items[i] for i in idx[cut:]] if cut < len(idx) else []
    return train, val

def extract_question(content: str) -> str:
    text = content.strip()
    m = re.search(r"Question:\s*(.*?)\s*Text chunks:", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # fallback: grab last "Question:" line
    allq = re.findall(r"Question:\s*(.*)", text)
    return allq[-1].strip() if allq else ""



def extract_chunks_as_strings(content: str):
    # split after "Text chunks:"
    parts = content.split("Text chunks:", 1)
    if len(parts) < 2:
        return []

    chunks_text = parts[1].strip()

    # regex to capture index + text
    pattern = re.compile(r"\[Chunk Index (\d+)\]\s*(.*?)(?=\[Chunk Index \d+\]|\Z)", re.DOTALL)
    chunks = []
    for match in pattern.finditer(chunks_text):
        chunks.append(match.group(2).strip())  # only keep text, ignore index

    return chunks



def chunk_text(text: str, tokenizer, max_len: int = MAX_SEQ_LEN, overlap: int = 80) -> List[str]:
    if overlap >= max_len:
        raise ValueError("`overlap` must be smaller than `max_len`.")
    tokens = tokenizer.encode(text, add_special_tokens=False)
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + max_len, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_str = tokenizer.decode(chunk_tokens).strip()
        if chunk_str:
            chunks.append(chunk_str)
        if end == len(tokens):
            break
        start = end - overlap
    return chunks


# =========================
# Datasets (Stage 1 & 2)
# =========================

def build_stage1_examples(
    records: List[Dict[str, Any]],
    tokenizer,
    pos_threshold: int = POS_THRESHOLD,
    max_len: int = 400,
    overlap: int = 50
) -> List[InputExample]:
    """
    Build (query, positive_subchunk_text) pairs where qrel >= pos_threshold.
    Uses chunk_text() to safely split long chunks before creating training examples.
    """
    examples: List[InputExample] = []

    for rec in records:
        content = rec["messages"][0]["content"]
        q = extract_question(content)
        chunks = extract_chunks_as_strings(content)
        qrel = {int(k): int(v) for k, v in rec["qrel"].items()}

        # Choose positive indices
        pos_idxs = [i for i, v in qrel.items() if v >= pos_threshold]
        if not pos_idxs and len(qrel) > 0:
            # fallback to best chunk if none >= threshold
            best = max(qrel, key=qrel.get)
            pos_idxs = [int(best)]
        if not pos_idxs:
            continue

        for i in pos_idxs:
            if 0 <= i < len(chunks):
                sub_chunks = chunk_text(chunks[i], tokenizer, max_len=max_len, overlap=overlap)
                for sc in sub_chunks:
                    if sc.strip():  # skip empty strings
                        examples.append(InputExample(texts=[q, sc]))

    return examples


def build_stage2_examples(records: List[Dict[str, Any]]) -> List[InputExample]:
    """
    Build (query, more_relevant_chunk, less_relevant_chunk, margin) triplets
    using the full ordinal labels in qrel (e.g., 2 > 1 > 0).
    """
    examples: List[InputExample] = []
    for rec in records:
        content = rec["messages"][0]["content"]
        q = extract_question(content)
        chunks = extract_chunks_as_strings(content)
        qrel = {int(k): int(v) for k, v in rec["qrel"].items()}

        items = list(qrel.items())  # (idx, label)
        for (i1, s1), (i2, s2) in itertools.permutations(items, 2):
            if s1 > s2 and 0 <= i1 < len(chunks) and 0 <= i2 < len(chunks):
                margin = float(s1 - s2)  # ordinal gap (1..)
                examples.append(InputExample(texts=[q, chunks[i1], chunks[i2]], label=margin))
    return examples


# =========================
# Metrics (MAP@K, MRR@K, nDCG@K, Acc@1)
# =========================

def compute_metrics(
    model: SentenceTransformer,
    records: List[Dict[str, Any]],
    tokenizer=None,
    max_len: int = MAX_SEQ_LEN,
    overlap: int = 50,
    k: int = MAP_AT_K
) -> Tuple[float, float, float, float]:
    if not records:
        return 0.0, 0.0, 0.0, 0.0

    device = model.device
    maps, reciprocal_ranks, ndcgs = [], [], []
    acc_hits = 0

    for rec in records:
        content = rec["messages"][0]["content"]
        q = extract_question(content)
        docs = extract_chunks_as_strings(content)
        if not q or not docs:
            continue

        qrel = {int(k): int(v) for k, v in rec["qrel"].items()}
        relevant_docs = {i for i, v in qrel.items() if v >= EVAL_THRESHOLD}

        # Safe chunking
        safe_chunks, doc_map = [], []
        for doc_idx, doc in enumerate(docs):
            sub_chunks = chunk_text(doc, tokenizer, max_len=max_len, overlap=overlap)
            safe_chunks.extend(sub_chunks)
            doc_map.extend([doc_idx] * len(sub_chunks))

        # Encode
        embs = model.encode(
            [q] + safe_chunks,
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False,
            device=device
        )
        q_emb, chunk_embs = embs[0], embs[1:]
        sims = util.cos_sim(q_emb, chunk_embs).flatten()

        # Collapse sub-chunks to parent doc scores
        doc_scores = defaultdict(float)
        for sub_idx, score in enumerate(sims):
            parent_idx = doc_map[sub_idx]
            doc_scores[parent_idx] = max(doc_scores[parent_idx], float(score))

        ranked_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
        ranked_indices = [doc_idx for doc_idx, _ in ranked_docs]

        # Acc@1
        if ranked_indices and ranked_indices[0] in relevant_docs:
            acc_hits += 1

        # MAP@k
        hits, precisions = 0, []
        for rank_pos, idx in enumerate(ranked_indices[:k], start=1):
            if idx in relevant_docs:
                hits += 1
                precisions.append(hits / rank_pos)
        ap = (sum(precisions) / max(len(relevant_docs), 1)) if precisions else 0.0
        maps.append(ap)

        # MRR@k
        rr = 0.0
        for rank_pos, idx in enumerate(ranked_indices[:k], start=1):
            if idx in relevant_docs:
                rr = 1.0 / rank_pos
                break
        reciprocal_ranks.append(rr)

        # nDCG@k
        dcg = 0.0
        for rank_pos, idx in enumerate(ranked_indices[:k], start=1):
            rel = qrel.get(idx, 0)
            dcg += (2**rel - 1) / log2(rank_pos + 1)

        ideal_rels = sorted(qrel.values(), reverse=True)[:k]
        idcg = sum((2**rel - 1) / log2(i + 2) for i, rel in enumerate(ideal_rels))
        ndcg = dcg / idcg if idcg > 0 else 0.0
        ndcgs.append(ndcg)

    n = max(len(maps), 1)
    mapk = sum(maps) / n
    mrrk = sum(reciprocal_ranks) / n
    ndcgk = sum(ndcgs) / n
    acc1 = acc_hits / n
    return mapk, acc1, mrrk, ndcgk

# =========================
# Training + Save
# =========================
def train_and_save():
    set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Loading dataset from: {DATA_PATH}")
    records = load_jsonl(DATA_PATH)
    train_recs, val_recs = train_val_split(records, VAL_RATIO, SEED)
    print(f"Total: {len(records)} | Train: {len(train_recs)} | Val: {len(val_recs)}")

    # Load base model
    model = SentenceTransformer("sentence-transformers/multi-qa-MiniLM-L6-cos-v1")

    model.max_seq_length = MAX_SEQ_LEN
    print("Model device:", model.device)
    
    # Before fine-tuning metrics
    if val_recs:
        hf_model_name = model[0].auto_model.config._name_or_path
        tokenizer = AutoTokenizer.from_pretrained(hf_model_name)
    """
        map5, acc1, mrr5, ndcg5 = compute_metrics(model, val_recs, tokenizer=tokenizer)

        print(f"[Before FT] MAP@{MAP_AT_K}: {map5:.4f} | Acc@1: {acc1:.4f} | MRR@{MAP_AT_K}: {mrr5:.4f} | nDCG@{MAP_AT_K}: {ndcg5:.4f}")
    """
    # ---------- Stage 1: Contrastive (MNRL) ----------
    print(f"\n=== Stage 1: Contrastive training (qrel >= {POS_THRESHOLD} as positives) ===")
    s1_examples = build_stage1_examples(train_recs,tokenizer)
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
    model.save(OUTPUT_DIR)
    pdb.set_trace()

    if val_recs:
        map5, acc1, mrr5, ndcg5 = compute_metrics(model, val_recs, tokenizer=tokenizer)
        print(f"[After S1]  MAP@{MAP_AT_K}: {map5:.4f} | Acc@1: {acc1:.4f} | MRR@{MAP_AT_K}: {mrr5:.4f} | nDCG@{MAP_AT_K}: {ndcg5:.4f}")

    # ---------- Stage 2: Pairwise (MarginMSELoss) ----------
    print("\n=== Stage 2: Pairwise ranking (MarginMSELoss with ordinal gaps) ===")
    s2_examples = build_stage2_examples(train_recs)
    print(f"Stage 2 examples: {len(s2_examples)}")
    s2_loader = DataLoader(s2_examples, batch_size=S2_BATCH, shuffle=True, drop_last=False)
    s2_loss = losses.MarginMSELoss(model)

    model.fit(
        train_objectives=[(s2_loader, s2_loss)],
        epochs=S2_EPOCHS,
        warmup_steps=S2_WARMUP,
        optimizer_params={'lr': S2_LR},
        show_progress_bar=True
    )

    if val_recs:
        map5, acc1, mrr5, ndcg5 = compute_metrics(model, val_recs, tokenizer=tokenizer)
        print(f"[After S2]  MAP@{MAP_AT_K}: {map5:.4f} | Acc@1: {acc1:.4f} | MRR@{MAP_AT_K}: {mrr5:.4f} | nDCG@{MAP_AT_K}: {ndcg5:.4f}")

    # Save
    print(f"\nSaving model to: {OUTPUT_DIR}")
    model.save(OUTPUT_DIR)
    print("Done.")


# =========================
# Inference helper (top-5 chunk indices)
# =========================
def rank_chunks(model: SentenceTransformer, content: str, topk: int = 5) -> List[int]:
    q = extract_question(content)
    chunks = extract_chunks_as_strings(content)
    if not q or not chunks:
        return []

    embs = model.encode([q] + chunks, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False, device=model.device)
    q_emb, ch_embs = embs[0], embs[1:]
    sims = util.cos_sim(q_emb, ch_embs).flatten()
    ranked = torch.argsort(sims, descending=True).tolist()
    return ranked[:topk]


if __name__ == "__main__":
    train_and_save()
