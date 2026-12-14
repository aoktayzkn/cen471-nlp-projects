# CEN471 NLP Project III: Summarizing Long Documents with a Local LLM

Author: Ali Oktay Özkan, Çukurova University, Department of Computer Engineering

> **Draft.** This file will be finalized when the project is complete.

Long government reports from GovReport do not fit into the context window used here (`num_ctx = 4096`). They are summarized with Map-Reduce by `gemma3:4b` via Ollama and compared, with ROUGE, against a baseline that summarizes only the truncated beginning. No cloud API is used.

## Current results

Mean F1 over 5 test documents:

| System | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| Map-Reduce, chunks of 2000 tokens | 45.6 | 13.9 | 19.0 |
| Map-Reduce, chunks of 1000 tokens | 46.8 | 12.4 | 19.3 |
| Truncated baseline | 49.0 | 15.3 | 18.7 |

Map-Reduce does not clearly beat the baseline on ROUGE. On the main document (id 656), 15 facts taken from its beginning, middle and end were checked by hand: Map-Reduce states 5 (chunks of 2000) and 6 (chunks of 1000) correctly, the baseline 2 (`results/key_facts.csv`). This check covers one document and one annotator.

## Method

1. **Chunking:** the reports have no paragraph breaks, so whole sentences (NLTK) are packed up to a token budget. Tokens are counted with the model's own tokenizer. A last chunk below 25% of the budget joins the previous one.
2. **Map:** each chunk is summarized on its own.
3. **Reduce:** the section summaries are joined in document order and summarized once more. If they do not fit, they are first condensed in groups.
4. **Baseline:** the first whole sentences up to 2896 tokens, summarized with the same final prompt.

## Reproducibility details

| Item | Value |
|---|---|
| Model | `gemma3:4b`, quantization `Q4_K_M` |
| Ollama version | 0.35.1 (Python client `ollama` 0.6.3) |
| Temperature, seed | 0, 42 |
| Context length (`num_ctx`) | 4096 |
| Final summary | about 500 words requested, `num_predict` 1000 |
| Map target | 0.05 words per input token, `num_predict` 0.3 x chunk tokens + 100 |
| Data | [GovReport](https://huggingface.co/datasets/ccdv/govreport-summarization), revision `4e21184e01ae8017e2c036e180fe5e541fef60a0` |
| Sampling | seed 42 among reports of 9,000-15,000 words; 1 validation and 5 test documents |
| ROUGE | `rouge-score` 0.1.2 with stemming |

Settings were tuned on the validation document only. The full prompts are stored in every file under `data/outputs/`.

## Setup

```bash
python -m venv venv
venv\Scripts\activate            # Windows
pip install -r requirements.txt
ollama pull gemma3:4b
```

## Run (from the repository root)

```bash
python project_3_summarization/src/data_loader.py                 # sample the documents (already saved in data/raw)
python project_3_summarization/src/token_count.py                 # document tokens against num_ctx
python project_3_summarization/src/chunker.py --size 2000         # show the chunks
python project_3_summarization/src/summarize.py --split test --id 656 --size 2000
python project_3_summarization/src/evaluate.py --split test       # ROUGE table
python project_3_summarization/src/live_demo.py                   # live test used in the video
```

The test results use the output files ending in `efa128`; the other `val_*` files are earlier tuning runs.

## Files

| Path | Content |
|---|---|
| `src/` | Scripts listed above |
| `data/raw/` | Sampled reports and their human-written summaries |
| `data/outputs/` | One JSON file per summarization run |
| `results/` | Token counts, ROUGE tables, key-fact check |
