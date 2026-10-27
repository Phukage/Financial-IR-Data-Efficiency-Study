# Release validation

- Original Python/notebook files unchanged: 59 SHA-256 comparisons passed.
- Provenance hashes passed for 25 source files; 23 byte-identical copies and 2 notebook extractions.
- Python syntax compilation passed for 25 scripts without importing or executing training code.
- New baseline response adapter passed string, text-block and invalid-content checks.
- Extracted scripts contain no notebook shell hooks or original Databricks hostname.
- Payload extension allowlist passed; no notebooks, datasets, weights, logs, caches or binary files.
- Entire text payload passed token-pattern scan and exact comparisons against local environment secret values; values were not printed.

## Preserved debugger breakpoints

- experiments/checkpoint_sources/reranker_hard_only_90.py:253
- finetune_raranker_hardmining.py:251
- finetune_raranker_hardmining.py:289
- train_chunk_ranker.py:306

No model downloads, GPU training, benchmark runs, API calls, dependency installation, staging, commits or pushes were performed. Secret scanning is heuristic and does not prove absence of all sensitive content. Git clone and checkout verification remain blocked by network connectivity. The existing README and LICENSE were not accessed locally or altered.
