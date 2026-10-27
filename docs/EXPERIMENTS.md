# Review of source embedded in model folders

Only Python source was copied; model-folder artifacts are excluded.
SOURCE_PROVENANCE.json records exact source paths and hashes.

| Preserved file under experiments/checkpoint_sources/ | Difference from root version |
| --- | --- |
| reranker_hard_only_90.py | 90th-percentile mining, hard-negative-only pairs, epoch-3 initialization, different validation schedule; retains debugger breakpoint |
| reranker_oct18_original.py | Earlier pair construction, shorter candidate encoding limit, different learning rate and validation frequency; no warmup scheduler import |
| reranker_oct18_v2.py | Active graded pair builder, capped chunk/pair sampling, fixed sequence length, initialization from a pretrained cross-encoder |
| retriever_unfiltered.py | Uses positive chunks without the root script's truncation/filtering; more frequent validation; explicit utility definitions |
| retriever_filtered.py | Rejects short/long/low-word-count positives instead of truncating; tracks filtering and validates more frequently |

checkpoints/finetuned_reranker_hardmining/finetune_raranker_hardmining.py is identical
to the root file and was deduplicated.
finetuned_doc_type_ranker_best/finetune_reranker_oct18.py is also identical to its
root counterpart and was deduplicated. Notebook autosave folders are excluded.
The snapshots are historical experiments, not recommended defaults or validated
reproductions. Different negative selection and validation policies can make
metrics incomparable without controlling data splits and evaluation settings.
