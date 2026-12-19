"""Count the tokens of each document with the model's own tokenizer and compare them with num_ctx.

Run from the repository root:
    python project_3_summarization/src/token_count.py
"""
import argparse
import csv
import json
from pathlib import Path

import nltk
import ollama

MODEL = "gemma3:4b"
NUM_CTX = 4096         # context window used by the summarization pipeline
COUNT_NUM_CTX = 32768  # only for counting: large enough to hold a whole document
DATA_DIR = Path("project_3_summarization/data/raw")
RESULTS_DIR = Path("project_3_summarization/results")

_model = MODEL  # model in use; changed with --model


def use_model(name):
    global _model
    _model = name


def current_model():
    return _model


def model_suffix():
    """Added to file names for a comparison model, so the main model's files keep their names."""
    return "" if _model == MODEL else "_" + _model.replace(":", "-").replace("/", "-")


def thinking_off():
    """Thinking models (such as qwen3.5) must answer directly; other models get no extra argument."""
    capabilities = ollama.show(_model).get("capabilities") or []
    return {"think": False} if "thinking" in capabilities else {}


def read_docs(split):
    path = DATA_DIR / f"{split}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run from the repository root.")
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def split_sentences(text):
    nltk.download("punkt_tab", quiet=True)  # sentence splitter data, downloaded once
    return nltk.sent_tokenize(text)


def raw_count(text):
    """Tokens Ollama reads for the text alone: raw=True skips the chat template."""
    response = ollama.generate(model=_model, prompt=text, raw=True,
                               options={"num_predict": 1, "num_ctx": COUNT_NUM_CTX})
    return response["prompt_eval_count"]


def special_tokens():
    """Tokens added to every request (beginning-of-text), found by repeating a one-token word."""
    return 2 * raw_count("hello") - raw_count("hello hello")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL)
    use_model(parser.parse_args().model)

    # If Ollama reported only uncached tokens, a repeated text would give a smaller count
    probe = "The committee reviewed the annual budget report."
    if raw_count(probe) != raw_count(probe):
        raise SystemExit("Token counts differ for the same text, so they cannot be trusted.")
    extra = special_tokens()
    quantization = ollama.show(_model)["details"]["quantization_level"]
    print(f"{_model} ({quantization}), pipeline num_ctx = {NUM_CTX}, "
          f"special tokens per request = {extra}")

    rows = []
    for split in ("val", "test"):
        for doc in read_docs(split):
            sentences = split_sentences(doc["report"])
            print(f"{split} {doc['id']}: counting {len(sentences)} sentences...")
            per_sentence = [raw_count(sentence) - extra for sentence in sentences]
            whole = raw_count(doc["report"]) - extra
            rows.append({
                "split": split,
                "id": doc["id"],
                "words": len(doc["report"].split()),
                "sentences": len(sentences),
                "tokens": whole,
                "sentence_sum": sum(per_sentence),
                "difference_percent": round(100 * (sum(per_sentence) - whole) / whole, 2),
                "longest_sentence": max(per_sentence),
                "times_num_ctx": round(whole / NUM_CTX, 2),
            })
            print(f"  {whole} tokens = {rows[-1]['times_num_ctx']} x num_ctx | sum of sentences "
                  f"{rows[-1]['sentence_sum']} ({rows[-1]['difference_percent']:+}%) | "
                  f"longest sentence {rows[-1]['longest_sentence']}")

    output = RESULTS_DIR / f"token_counts{model_suffix()}.csv"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
