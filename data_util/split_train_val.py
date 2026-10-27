import json, random, torch
from typing import List, Dict

SEED = 42
VAL_RATIO = 0.05

def set_seed(seed: int = SEED):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def load_jsonl(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def save_jsonl(path: str, records: List[Dict]):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

def split_jsonl(input_path: str, train_path: str, val_path: str, val_ratio: float = VAL_RATIO):
    set_seed(SEED)
    records = load_jsonl(input_path)
    random.shuffle(records)
    cut = int(len(records) * (1 - val_ratio))
    train_records, val_records = records[:cut], records[cut:]

    save_jsonl(train_path, train_records)
    save_jsonl(val_path, val_records)

    print(f"Split {input_path}:")
    print(f"  Total:      {len(records)}")
    print(f"  Train:      {len(train_records)} -> {train_path}")
    print(f"  Validation: {len(val_records)} -> {val_path}\n")


if __name__ == "__main__":
    # Document ranking dataset
    split_jsonl(
        "document_ranking_kaggle_dev.jsonl",
        "document_ranking_train.jsonl",
        "document_ranking_val.jsonl"
    )

    # Chunk ranking dataset
    split_jsonl(
        "chunk_ranking_kaggle_dev.jsonl",
        "chunk_ranking_train.jsonl",
        "chunk_ranking_val.jsonl"
    )
