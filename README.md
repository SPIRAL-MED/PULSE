# Human–AI Co-reasoning for Clinical Diagnosis with Evidence-Integrated Language Agent

## Overview

Given a patient's clinical information, this system:

1. **Multi-agent Diagnosis Reasoning** — Runs multiple parallel LLM agents to independently reason about the patient's primary diagnosis.
2. **Reasoning Summarization** — Aggregates all reasoning traces and extracts the top-10 candidate diagnoses.
3. **Keyword Translation** — Generates English PubMed search keywords for each candidate diagnosis.
4. **PubMed Search** — Queries PubMed for relevant literature and fetches article abstracts.
5. **Evidence Extraction** — Extracts incremental diagnostic information from retrieved abstracts to support differential diagnosis.
6. **Re-ranking** — Re-ranks candidate diagnoses using both clinical reasoning and literature evidence, producing a final primary diagnosis and three ranked differential diagnoses.

Intermediate results are cached to disk, allowing the pipeline to resume from the last completed step.

## Project Structure

```
├── search_pubmed.py     # PubMed API client (search, fetch, extract)
├── total_process.py     # Main diagnostic agent pipeline
└── README.md
```

## Requirements

- Python 3.8+
- Dependencies:

```bash
pip install openai requests jsonlines tqdm
```

## Configuration

All credentials and paths are read from environment variables. Set them before running:

```bash
# LLM API (OpenAI-compatible endpoint)
export LLM_API_BASE_URL="https://your-llm-endpoint/v1"
export LLM_API_KEY="your-api-key"

# PubMed search API
export PUBMED_API_BASE_URL="https://your-pubmed-api-endpoint"
export PUBMED_API_TOKEN="your-bearer-token"
export PUBMED_CLIENT_ID="your-client-id"

# Case data directory (used by CLI entry point, default: ./Cases)
export CASE_ROOT="/path/to/your/cases"
```

You can also tune these constants in `total_process.py`:

| Variable | Description |
|---|---|
| `SAVE_ROOT` | Directory for intermediate and final results |
| `MIN_PARALLEL_NUM` | Max parallel workers for multiprocessing |

## Usage

### As a Library

```python
from total_process import agent_flow

case_info = "Patient clinical information text..."
reranked_diagnosis, ref_doc_list = agent_flow(
    case_info,
    agent_num=8,      # number of parallel reasoning agents
    case_id="case_01" # subdirectory name for caching results
)
```

### Batch Processing (CLI)

```bash
python total_process.py
```

This processes all `.json` case files from the configured `case_root` directory. Each case file should contain a `case_info` key with the patient's clinical text.

### PubMed Search Only

```python
from search_pubmed import post_query_doc, extract_ids, post_query_content, extract_content

response = post_query_doc("diabetes")
id_list = extract_ids(response)
content = post_query_content(id_list)
result = extract_content(content)
print(result["aggregatedString"])       # combined abstracts
print(result["markdownReferences"])     # formatted reference links
```

## Output

Results are saved per case under `SAVE_ROOT/<case_id>/`:

| File | Content |
|---|---|
| `diagnosis_results.json` | Raw reasoning outputs from all agents |
| `summarized_reasoning.json` | Top-10 candidate diagnoses |
| `keyword_generation_results.json` | English search keywords |
| `keywords.json` | Merged diagnosis + keyword list |
| `search_results.json` | PubMed search and extraction results |
| `reranked_diagnosis.json` | Final primary + differential diagnoses |
