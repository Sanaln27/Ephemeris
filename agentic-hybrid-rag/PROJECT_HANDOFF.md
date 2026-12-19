# Project handoff: Agentic Hybrid RAG

**Purpose:** quick transfer of the current implementation, results, and next steps. This describes the checked-in project as it exists; it does not imply that every script has been run successfully.

## In one minute

This repository is a Python prototype with two related but distinct efforts:

1. **Document Q&A prototype:** loads local documents, chunks them, stores dense embeddings in Chroma, retrieves the top three chunks, and asks an LLM to answer from them. An optional LangChain agent wraps this in a CLI and has JSON conversation-memory code.
2. **Retrieval research/evaluation:** compares BM25 with dense retrieval on the BEIR SciFact test set, and contains separate experiments that retrieve chunks and score their relevance with TEV/Ollama.

There is **no combined BM25+dense hybrid/reranking pipeline** in the current application. The README's MySQL and general ingestion description is stale: MySQL is commented out, and current application indexing reads from `data1/`.

## What is implemented

- **Dense document indexing:** `retriver/Dense/dc_loader.py` loads PDF, TXT, CSV, DOCX, and an `.xlsx` entry mapped to `UnstructuredMarkdownLoader`. `retriver/Dense/chunking.py` splits LangChain documents into 500-character chunks with 100-character overlap, hashes source/chunk/content for IDs, skips IDs already in Chroma, and records an indexing timestamp. `retriver/Dense/store_db.py` configures persistent Chroma at `Chroma_db/` using the configured embedding model.
- **Dense document Q&A:** `retriver/Dense/retriver.py` fetches three chunks and prints their contents and metadata. `retriver/Dense/generator.py` supplies source, timestamp, and chunk content to the prompt in `prompts/rag_prompt.py`; the prompt instructs the LLM to use only relevant chunk content and say when evidence is missing.
- **Agent wrapper:** `app.py` creates a LangChain agent with `rag_tool`, reads prior messages, accepts CLI input, and exits on `exit`. A MySQL tool is present only as commented-out code. `sample.py` is another direct Q&A loop, but contains an exit-check bug (compares the method rather than calling it).
- **BM25 chunk retrieval:** `retriver/BM25/retrive.py` reads `data/chunks.jsonl` and `data/queries.jsonl`, uses `rank_bm25`, retrieves top three chunks, and writes `data/bm25_results.jsonl`.
- **BEIR SciFact benchmark:** `evaluation/scifact_retrieval.py` computes BM25 and dense rankings for labeled test queries; it writes metric JSON and an SVG chart. The checked-in result reports BM25 NDCG@10 0.6519, Recall@10 0.7740, MRR@10 0.6186; dense reports 0.7242, 0.8549, 0.6903. These are stored results, not a fresh run verified for this handoff.
- **Chunk and TEV experiments:** `chunks/chunking.py` chunks a JSONL corpus; `test_tev.py` evaluates a sample of BM25 results with an Ollama TEV call. `evaluate_method/BM25.py` compares saved TEV relevance scores to SciFact qrels with classification metrics. `evaluation/dense_chunk_qrels.py` and saved JSON artifacts support a separate dense-chunk/TEV experiment. The saved dense chunk metrics say 24,677 chunks and 300 queries, but report `nDCG@3` above 1 (1.1317); investigate metric validity before citing it.
- **Conversation memory prototype:** `memory/conversation.py` reads and writes JSON history; `memory/memory_agent.py` appends turns and requests a summary at a threshold; `memory/summary.py` contains summarization code.

## Repository map

| Path | Role / current state |
|---|---|
| `app.py` | Agent CLI entry point (at repository root; described above). |
| `model/config.py` | Chat and embedding clients; see configuration note below. |
| `tools/tools.py` | Active RAG tool; MySQL code commented out. |
| `retriver/Dense/` | File loading, indexing, persistent store, retrieval, generation, and small CLI scripts. Directory spelling `retriver` is used throughout. |
| `retriver/BM25/` | BM25 prototypes; scripts use relative paths and are not consistently wired to the application. |
| `chunks/` | JSONL corpus-to-chunks experiment. |
| `evaluation/` | SciFact evaluation, qrels helper, saved metrics. |
| `evaluate_method/` | Earlier dense/BM25 and TEV evaluation scripts. |
| `memory/` | File-backed conversation and summary prototype; currently has import/path problems. |
| `data/` | SciFact corpus, queries, qrels, and saved BM25/dense/TEV results. Qrels subdirectory is misspelled `querl/`. |
| `data1/` | Current document-Q&A source files (three resume/policy documents at inspection). |
| `Chroma_db_scifact/` | Existing SciFact dense benchmark index, ignored status not established; do not delete casually. |
| `Chroma_db/` | Runtime document-Q&A index location; absent in the inspected directory listing. |
| `README.md` | Historical description; does not accurately describe current entry points/configuration. |
| `pyproject.toml`, `uv.lock`, `requirements.txt` | Dependency manifests. `requirements.txt` is a large pinned environment list rather than a focused project dependency list. |

## Setup and configuration

- Python requirement in `pyproject.toml`: **3.11+**. The repository has both `uv.lock` and `requirements.txt`; use `uv sync` from this directory for the declared project dependencies, or install from the requirements file if intentionally reproducing that environment.
- `model/config.py` loads `.env` and requires `OPENAI_API_KEY`. It configures both chat and embeddings through `https://api.aicredits.in/v1`; chat model is `openai/gpt-6-luna`, embedding model is `text-embedding-3-small`. The key name is OpenAI-compatible, but the configured base URL is a third-party endpoint. Confirm access/model availability before relying on it.
- **Never commit `.env` or expose its contents.** It is ignored by `.gitignore`.
- The repository root should be the working directory for most commands because several modules use relative paths (`data1`, `Chroma_db`, `memory/...`).

## How to run (intended entry points)

From `agentic-hybrid-rag/` after installing dependencies and configuring `.env`:

```powershell
python retriver/Dense/test.py   # builds/adds chunks from data1 into Chroma_db
python app.py                   # agent Q&A CLI; type exit to quit
python evaluation/scifact_retrieval.py  # BM25+dense SciFact benchmark; calls embedding endpoint
```

The `test.py` indexing script calls `build_vector_database()`. The SciFact benchmark expects `data/corpus.jsonl`, `data/queries.jsonl`, and `data/querl/test.tsv`; its dense phase calls the configured embedding service and persists a separate index under `Chroma_db_scifact/`. It may incur endpoint usage and write/update the index and evaluation outputs.

The direct dense CLI scripts `retriver/Dense/app.py` and `retriver/Dense/run.py` have known defects described below; prefer `python app.py` only after fixing agent imports/memory, or call `generate_answer()` from a small controlled script.

## What is not done / known blockers

1. **Current agent launch is not reliable.** Root `app.py` imports `memory.memory_agent`, which imports `fhfh.memory...`; no `fhfh` package exists in this repository. Correct the package imports. Also `memory/conversation.py` does not persist the new user/assistant turns in the observed code path: `memory_agent` calls `add_msg`, but import failure currently prevents it running. Verify history and summary flow after fixing.
2. **Dense indexer is not safely repeatable for changed files.** It skips exact content-derived IDs but never removes old chunks when a source changes or disappears. Chunk IDs include the per-source chunk number, which can shift after edits. Add source-level reconciliation/deletion if reliable reindexing is needed.
3. **Paths and input schemas are inconsistent.** `retriver/Dense/dense.py` points under `retriver/data/queries.jsonl` while observed benchmark inputs are in root `data/`; it expects `query_id`/`query`, whereas BM25 expects `_id`/`text`. `chunks/chunking.py` uses `../data/...` paths relative to the current working directory, not its own file. BM25 scripts also use CWD-relative paths. Standardize paths and schemas.
4. **Several script bugs:** `retriver/Dense/app.py` and `test_rag.py` use `question.lower == "exit"` rather than `question.lower() == "exit"`. `evaluate_method/dense.py` uses `json.load(line)` for JSONL (should parse each line) and has other unfinished code. Some test files are manual scripts rather than automated tests.
5. **Loader mismatch:** README claims Markdown support, but `dc_loader.py` does not map `.md`; it maps `.xlsx` to a Markdown loader, which is likely incorrect. Confirm intended spreadsheet support and add the right loader. `get_files()` only scans the immediate directory.
6. **Memory is not integrated correctly:** summary code imports `fhfh.memory.conversation`; summary uses a relative path; the app sends raw dict history into the agent; and summary creation does not appear to replace/trim history or add the summary back to the prompt. Design and validate persistence before relying on it.
7. **Benchmark artifacts need reproducibility checks:** `scifact_test_metrics.json` has plausible stored metrics but its dense collection name in code is `scifact_test_benchmark`; a separate `dense_chunk_metrics.json` refers to collection `ragmeter_scifact_chunks` and contains a metric above 1. Keep the document-level benchmark and chunk/TEV experiment distinct; verify exact scripts/data/metrics and regenerate artifacts before reporting results.
8. **No production packaging or service:** no API/server, UI, deployment setup, CI, or clearly maintained automated test suite is present. Error handling, logging, citations, input validation, and operational controls are prototype-level.
9. **README/dependency cleanup remains:** update README to current project behavior, use a focused dependency declaration, and remove unused dependencies only after confirming each experimental script's needs.
10. **Hybrid retrieval remains future work:** there are separate dense and BM25 experiments, but no rank fusion, reranking, or measured end-to-end hybrid implementation. The name “hybrid” currently describes the project direction, not a completed pipeline.

## Suggested takeover order

1. Decide whether the immediate goal is **document Q&A** or **SciFact retrieval research**; they use different data, indexes, and entry points.
2. Fix `fhfh` imports and memory behavior, then make document-Q&A paths/configuration deterministic.
3. Make indexing reconcile changed/deleted sources and verify supported file loaders against actual inputs.
4. For research, reproduce the SciFact BM25 and dense numbers from a clean, documented environment; validate the >1 chunk nDCG separately.
5. Only then implement and evaluate a true hybrid method (for example BM25+dense candidate fusion/reranking) on the same fixed split and qrels.
6. Replace the historical README with verified setup, commands, expected inputs/outputs, and evaluation protocol.

## Confidence / scope

This handoff was prepared by inspecting the repository files, stored JSON metrics, directory/data inventory, and Git status. No application, index build, benchmark, or automated test suite was run during preparation. Treat saved metrics as existing artifacts until reproduced. The repository was on branch `main` and reported one commit ahead of `origin/main`; no tracked working-tree changes were reported at inspection.
