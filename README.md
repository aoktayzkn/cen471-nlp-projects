# CEN471 - Natural Language Processing Course Projects

Three NLP course projects built on local LLMs (Ollama).

| Project | Topic | Status |
|---|---|---|
| **Project 1** | Structured JSON classification and entity extraction on IMDB reviews: prompt-only vs. schema-constrained decoding | **Complete**, see [project_1_structured_extraction](project_1_structured_extraction/README.md) |
| **Project 2** | English to Turkish machine translation with `gemma3:4b` and metric evaluation (BLEU, chrF, METEOR) | **Complete**, see [project_2_translation](project_2_translation/README.md) |
| **Project 3** | Long-document summarization with Map-Reduce under a limited context window (`gemma3:4b`; `gemma3:1b` and `qwen3.5:9b` for comparison), evaluated with ROUGE | **Complete**, see [project_3_summarization](project_3_summarization/README.md) |

## Setup

```bash
git clone https://github.com/aoktayzkn/cen471-nlp-projects.git
cd cen471-nlp-projects

python -m venv venv
.\venv\Scripts\Activate.ps1      # Windows
# source venv/bin/activate        # Linux / macOS

pip install -r requirements.txt
ollama pull qwen2.5:7b    # Project 1
ollama pull gemma3:4b     # Project 2 & 3
ollama pull gemma3:1b     # Project 3
ollama pull qwen3.5:9b    # Project 3
```

Ollama must be installed and running. Run all commands from the repository root.

## Project 1 in short

Prompt-only JSON generation is compared with schema-constrained decoding (Ollama's `format` parameter) on 200 IMDB reviews. Schema-constrained decoding makes every output parseable and schema-valid (100% in all conditions) but does not change the model's sentiment judgment. Report (PDF), code, results and run instructions are in [project_1_structured_extraction](project_1_structured_extraction/README.md).

## Project 2 in short

150 English sentences from WMT18 are translated into Turkish with `gemma3:4b` (BLEU 15.71, chrF 52.38, METEOR 46.14 at temperature 0.1). Higher temperatures change the wording much more than the scores, and on 30 human-rated sentences none of the three metrics showed a clear relation to the ratings. Report (PDF), code, results and run instructions are in [project_2_translation](project_2_translation/README.md).

## Project 3 in short

Long US government reports from GovReport (9,000-15,000 words, about 3 to 4 times the context window `num_ctx` = 4096) are summarized with Map-Reduce by `gemma3:4b`: whole-sentence chunks of 2,000 or 1,000 tokens are summarized one by one and the section summaries are combined into a final summary of about 500 words. This is compared with a baseline that summarizes only the first 2,896 tokens (about a fifth of a report). On 5 test documents Map-Reduce does not beat the baseline in ROUGE-1 F1 (45.6 and 46.8 against 49.0), although on one document a hand check of 15 key facts favors it (5 and 6 correct against 2). With `gemma3:1b` and `qwen3.5:9b` Map-Reduce scores higher than the baseline (45.5 against 39.4, and 53.0 against 50.0). Errors that start in the Map step are copied into the final summary, and the Reduce step loses details. Report (PDF), code, results and run instructions are in [project_3_summarization](project_3_summarization/README.md).