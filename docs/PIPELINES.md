# Running and understanding the pipelines

Run from the repository root, using Python 3.10+ (the extracted inference script
uses union type annotations). Install requirements in an isolated environment;
requirements.txt is an inferred dependency list, not a tested lockfile.
Original source layout is retained to preserve imports and relative paths.

## Data and checkpoints

Acquire competition data through its authorized distribution channel. Supply the
original filenames locally; nothing is bundled. Labeled JSONL records have uuid,
messages and qrel; unlabeled evaluation records have _id and messages. qrel maps
original item indices to relevance grades. Message parsing expects the competition's
specific question/chunk formatting; an arbitrary JSON schema example is insufficient.

Training split helper: `python data_util/split_train_val.py` reads the document and
chunk development JSONL files and writes train/validation files. It loads records
into memory, including the multi-GiB chunk dataset. Check available memory first.

## Retrieval and reranking

`finetune_retriever.py` trains MiniLM using MultipleNegativesRankingLoss.
`two_stage_pipeline.py` segments chunks, runs dense retrieval and BM25L, fuses
rankings via RRF, selects candidate chunks/subchunks, and cross-encoder reranks.
`data_util.py` contains parsing, chunking, dense/hybrid/RRF evaluation helpers.

Example with externally supplied model directories:

```powershell
python two_stage_pipeline.py --data chunk_ranking_val.jsonl --retriever_model <retriever-directory> --reranker_model <reranker-directory> --k 5
```

This CLI requires qrel; it is an evaluation pipeline. Metrics include recall,
MAP, accuracy@1, MRR and nDCG. `--skip_stage1` loads a local candidate pool;
`--prepare_stage2_from_val` bypasses retrieval and is not end-to-end evaluation.
Generated pools may contain document text and labels; do not publish them.

## Training and experiments

- train_doc_type_ranker_oct19.py: document-type contrastive and margin training.
- train_chunk_ranker.py: earlier two-stage bi-encoder training.
- train_cross_encoder*.py and train_c2p_da_reranker.py: pairwise cross-encoder variants.
- finetune_reranker_oct18.py and finetuned_reranker_L12.py: reranker variants.
- finetune_raranker_hardmining*.py and finetune_reranker_hardmining*.py:
  hard-negative variants, including candidate-pool based stage-one mining.
- finetune_reranker_loss.py: graded-margin loss variant.
- run_experiment.py: chunk-length/overlap sweep. It records return codes rather
  than parsed benchmark metrics; each run can overwrite the same stage-one output.

Original spelling differences in filenames are intentional preservation.
Review each script's constants before running: some require prior checkpoints.

## Unlabeled submission inference

`python inference_submission.py` uses functions and settings from
inference(0.65904).ipynb without notebook outputs or interactive preview cells.
Its configuration remains at the top of the script, including dataset and model
paths. It ranks document types and uses dense/BM25L/RRF plus cross-encoder chunk
ranking, then writes submission.csv locally. The filename of its source notebook
does not validate a score or designate it as the best configuration.

## Checkpoint snapshots

From the repository root, run preserved snapshots as modules, for example:
`python -m experiments.checkpoint_sources.retriever_filtered`.
This keeps root-level helper imports available. Snapshot constants retain original
output directories, so do not run variants concurrently into the same locations.
See EXPERIMENTS.md for the review.
