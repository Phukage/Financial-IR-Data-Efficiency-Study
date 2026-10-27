# Agentic LLM baseline extraction

agentic_llm_baseline.py preserves the financial analyst prompt, token-aware
single-stage versus divide-and-conquer ranking, ranking normalization,
chunk/document task handling and submission generation from the baseline notebook.
No notebook file, output, data-preview cell or service hostname is included.

## Adaptations in the release copy only

- Removed notebook installation commands, connection probes, previews and top-level await.
- Replaced hard-coded Databricks URLs with environment variables; no original hostname remains.
- Retained both response implementations under distinct names. HTTP is the default;
  SDK transport selects the notebook's later implementation.
- Initialized the OpenAI extraction client that was commented out in the notebook.
- Normalized SDK message content supporting strings and text-block lists.
- Added explicit CLI input paths, a main guard and async client cleanup.

Set DATABRICKS_TOKEN, DATABRICKS_ENDPOINT and OPENAI_API_KEY privately. SDK transport
also needs DATABRICKS_BASE_URL, the actual compatible API base rather than an
invocation URL guessed from the notebook. Keys/endpoints are not bundled.

```powershell
python agentic_llm_baseline.py --chunk-data <authorized-chunk-eval.jsonl> --document-data <authorized-document-eval.jsonl> --transport http
```

The script calls Databricks for ranking and OpenAI for structured extraction;
execution sends input messages and model responses to those configured services.
It writes kaggle_submission.csv in the working directory, with concurrency one.
The model names remain databricks-gpt-oss-120b and gpt-4o-mini as in the source.
No external calls were made during preparation. Provider compatibility, permissions,
model availability and full runtime behavior have not been validated.

Inherited behavior: error handlers can return empty/default rankings; ranking
padding does not establish unique or valid item indices. Treat results as an
experimental baseline and inspect failures before submitting generated rankings.
