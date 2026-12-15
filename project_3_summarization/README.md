# CEN471 NLP Project III: Summarizing Long Documents with a Local LLM

Author: Ali Oktay Özkan, Çukurova University, Department of Computer Engineering

> **Draft.** This file will be finalized when the project is complete.

Long government reports from GovReport do not fit into the context window used here (`num_ctx = 4096`). They are summarized with Map-Reduce by local models via Ollama (main model `gemma3:4b`; `gemma3:1b` and `qwen3.5:9b` for comparison) and compared, with ROUGE, against a baseline that summarizes only the truncated beginning. No cloud API is used.

The report is `CEN471_NLP_Project3_Technical_Report.pdf`.

## Current results

Mean F1 over 5 test documents (ROUGE-1 / ROUGE-2 / ROUGE-L, seconds per document):

| Model | System | ROUGE-1 | ROUGE-2 | ROUGE-L | s/doc |
|---|---|---|---|---|---|
| gemma3:4b | Map-Reduce, 2000 | 45.6 | 13.9 | 19.0 | 32.3 |
| gemma3:4b | Map-Reduce, 1000 | 46.8 | 12.4 | 19.3 | 28.8 |
| gemma3:4b | Baseline | 49.0 | 15.3 | 18.7 | 6.9 |
| gemma3:1b | Map-Reduce, 2000 | 45.5 | 11.7 | 18.7 | 13.9 |
| gemma3:1b | Map-Reduce, 1000 | 45.7 | 13.1 | 19.0 | 18.2 |
| gemma3:1b | Baseline | 39.4 | 11.4 | 17.4 | 2.1 |
| qwen3.5:9b | Map-Reduce, 2000 | 53.0 | 16.8 | 22.0 | 45.5 |
| qwen3.5:9b | Map-Reduce, 1000 | 51.0 | 13.7 | 20.7 | 45.2 |
| qwen3.5:9b | Baseline | 50.0 | 15.9 | 18.7 | 14.1 |

With `gemma3:4b`, Map-Reduce does not beat the baseline on ROUGE; with the 1B and 9B models it does by a few points. On the main document (id 656), 15 facts taken from its beginning, middle and end were checked by hand for `gemma3:4b`: Map-Reduce states 5 (chunks of 2000) and 6 (chunks of 1000) correctly, the baseline 2 (`results/key_facts.csv`). This check covers one document, one annotator and one model; a first draft of the verdicts was prepared with an AI assistant and reviewed by the author.

![ROUGE by model](results/figures/rouge_by_model.png)

## Method

1. **Chunking:** the reports have no paragraph breaks, so whole sentences (NLTK) are packed up to a token budget. Tokens are counted with the model's own tokenizer. A last chunk below 25% of the budget joins the previous one.
2. **Map:** each chunk is summarized on its own.
3. **Reduce:** the section summaries are joined in document order and summarized once more. If they do not fit, they are first condensed in groups.
4. **Baseline:** the first whole sentences up to 2896 tokens, summarized with the same final prompt.

## Reproducibility details

| Item | Value |
|---|---|
| Models | `gemma3:4b` (main), `gemma3:1b`, `qwen3.5:9b`; all `Q4_K_M` |
| Model-specific | `qwen3.5:9b`: `think=False`, `presence_penalty` 0 (its default is 1.5), final cap 1100 tokens |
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
ollama pull gemma3:1b      # comparison
ollama pull qwen3.5:9b     # comparison
```

## Run (from the repository root)

```bash
python project_3_summarization/src/data_loader.py                 # sample the documents (already saved in data/raw)
python project_3_summarization/src/token_count.py                 # document tokens against num_ctx
python project_3_summarization/src/chunker.py --size 2000         # show the chunks
python project_3_summarization/src/summarize.py --split test --id 656 --size 2000
python project_3_summarization/src/evaluate.py --split test       # ROUGE table
python project_3_summarization/src/live_demo.py                   # live test used in the video
python project_3_summarization/src/summarize.py --split test --id 656 --size 2000 --model qwen3.5:9b   # other model
python project_3_summarization/src/evaluate.py --split test       # all models in one table
python project_3_summarization/src/plot.py                        # figures in results/figures
python project_3_summarization/src/reduce_overflow_demo.py        # Reduce with a lowered budget
```

Output files carry the model and a settings hash: `efa128` = gemma3:4b, `8dd0fb` = gemma3:1b, `5b499a` = qwen3.5:9b (test runs). The other `val_*` files are tuning runs on the validation document.

## Files

| Path | Content |
|---|---|
| `src/` | Scripts listed above (also `token_count.py`, `chunker.py`, `summarize.py`) |
| `data/raw/` | Sampled reports and their human-written summaries |
| `data/outputs/` | One JSON file per summarization run |
| `results/` | Token counts, ROUGE tables, key-fact check, `reduce_overflow_demo.json`, `figures/` |
| `CEN471_NLP_Project3_Technical_Report.pdf` | Technical report |
