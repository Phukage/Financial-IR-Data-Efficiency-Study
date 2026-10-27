# Code-only release candidate

The existing GitHub repository is https://github.com/hutuhehe/icaif25-agentic-retrieval-pipeline.
No repository has been created, no files staged, and no commit or push performed.

## Checkout status

`git clone` failed because this environment could not connect to github.com:443.
This folder is an overlay payload, NOT a Git checkout. The requested checkout step
remains incomplete. README.md and LICENSE are deliberately absent: apply this
payload to a real clone without replacing either existing file. Do not publish
this folder as a new repository or initialize a replacement history.

## Included source

All 17 original root Python scripts and data_util/split_train_val.py are preserved
byte-for-byte. The previous planning report incorrectly counted 18 original root
Python scripts. Five unique checkpoint snapshots are preserved byte-for-byte.
Two additional Python scripts are extracted from notebook source cells only.
See SOURCE_PROVENANCE.json for original locations, transformations and SHA-256.

## Excluded

No credentials, datasets, notebook files or outputs, model weights, candidate
pools, predictions, submissions, logs, caches, or training artifacts are included.
.env.example contains empty placeholders only. Dataset/model redistribution rights
have not been established. Do not add excluded material merely to make examples run.

## Known limitations

- Dependencies are inferred and unpinned; no reproducible environment is claimed.
- GPU training, full inference, external APIs and benchmark scores were not tested.
- Several original scripts hard-code local dataset and checkpoint paths, CUDA use,
  or execute work at module scope. Inspect before running or importing them.
- Debugger breakpoints are preserved in original experimental scripts; see CHECKS.md.
- Core reranking initializes aggregate scores to zero. Negative cross-encoder
  scores may therefore be omitted. No correctness fix was made to original code.
- No official evaluation parity or leaderboard score is claimed.
- Snapshot filenames mentioning recall values preserve provenance, not validation.
- Original notebook authorship/attribution should be checked before publishing the
  extracted LLM baseline under the repository's existing license.

## Applying to the existing repository

When GitHub connectivity is available, clone the existing URL into a separate,
empty directory. Record README.md and LICENSE hashes before copying this payload.
Copy the payload files only (no parent project files), verify those two hashes are
unchanged, and review `git status --short` and `git diff --no-index /dev/null <file>`
(or an editor diff for untracked files). Do not stage, commit or push until requested.
The manifest lists only this overlay; final repository size also includes the existing
README and LICENSE and excludes Git history. Keep docs/RELEASE_MANIFEST.json with
its payload: it records hashes for all other candidate files.
