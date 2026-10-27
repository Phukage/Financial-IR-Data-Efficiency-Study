import subprocess
import sys
import json
from datetime import datetime

max_lens = [300, 350, 400, 450]
overlaps = [ 50, 80]

data = "chunk_ranking_val.jsonl"
retriever_model = "checkpoints/retriever_finetuned_ep2_recall0.875_top80/epoch_2"
reranker_model = "checkpoints/finetuned_reranker_oct18/epoch_1"
max_subchunks = 5

total = len(max_lens) * len(overlaps)
count = 0

results = []
results_file = f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

for max_len in max_lens:
    for overlap in overlaps:
        count += 1
        print(f"\n{'='*50}")
        print(f"Experiment {count}/{total}: max_len={max_len}, overlap={overlap}")
        print(f"{'='*50}")
        
        cmd = [
            "python", "two_stage_pipeline.py",
            "--data", data,
            "--retriever_model", retriever_model,
            "--reranker_model", reranker_model,
            "--max_subchunks_per_chunk", str(max_subchunks),
            "--max_len", str(max_len),
            "--overlap", str(overlap)
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        exp_result = {
            "max_len": max_len,
            "overlap": overlap,
            "success": result.returncode == 0,
            "returncode": result.returncode
        }
        results.append(exp_result)
        
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        if result.returncode != 0:
            print(f"Error: {result.stderr[:200]}")

print(f"\n{'='*50}")
print("All experiments complete!")
print(f"{'='*50}")