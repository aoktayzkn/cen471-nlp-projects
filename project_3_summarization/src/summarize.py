"""Summarize a long report with Map-Reduce, plus a baseline that only sees its truncated beginning.

Run from the repository root:
    python project_3_summarization/src/summarize.py                        (validation document)
    python project_3_summarization/src/summarize.py --split test --size 1000
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import ollama

from chunker import make_chunks
from token_count import (MODEL, NUM_CTX, current_model, model_suffix, raw_count, read_docs,
                         special_tokens, split_sentences, thinking_off, use_model)

TEMPERATURE, SEED = 0, 42
# qwen3.5 ships with presence_penalty 1.5, which discourages repeating names and terms
MODEL_OPTIONS = {"qwen3.5:9b": {"presence_penalty": 0}}
# qwen3.5 writes longer than asked; a higher cap only avoids cutting its final summary off
FINAL_CAP = {"qwen3.5:9b": 1100}
FINAL_WORDS, FINAL_NUM_PREDICT = 500, 1000  # same target for every document and for the baseline
PROMPT_MARGIN = 200                         # room for the instructions and the chat template
INPUT_BUDGET = NUM_CTX - FINAL_NUM_PREDICT - PROMPT_MARGIN
MAP_WORDS_PER_TOKEN = 0.05                  # low on purpose: gemma3 wrote about 1.5x the requested length
OUT_DIR = Path("project_3_summarization/data/outputs")

SECTION_SYSTEM = (
    "You summarize one section of a long government report. "
    "Keep the key facts: names, cases, numbers, dates, decisions and conclusions. "
    "Use only information found in the section. "
    "Write plain paragraphs without headings, bullet points or introductory phrases."
)
FINAL_SYSTEM = (
    "You write the summary of a long government report. "
    "Cover the main points from the beginning, the middle and the end of the text. "
    "Use only information found in the text. "
    "Write plain paragraphs without headings, bullet points or introductory phrases."
)


def generate(system, user, num_predict):
    """One chat call. Stops if the input and the answer could not both fit into num_ctx."""
    response = ollama.chat(
        model=current_model(),
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        options={"temperature": TEMPERATURE, "seed": SEED, "num_ctx": NUM_CTX,
                 "num_predict": num_predict, **MODEL_OPTIONS.get(current_model(), {})},
        **thinking_off(),
    )
    prompt_tokens = response["prompt_eval_count"]
    if prompt_tokens + num_predict > NUM_CTX:
        raise SystemExit(f"Input of {prompt_tokens} + output of {num_predict} tokens exceeds {NUM_CTX}")
    return {
        "text": response["message"]["content"].strip(),
        "prompt_tokens": prompt_tokens,
        "output_tokens": response["eval_count"],
        "seconds": round((response.get("total_duration") or 0) / 1e9, 2),
        "cut_off": response.get("done_reason") == "length",  # hit num_predict before finishing
    }


def summarize_section(text, tokens):
    """Map step: the target length grows with the size of the section."""
    words = round(tokens * MAP_WORDS_PER_TOKEN)
    user = f"Summarize this section in about {words} words.\n\n{text}"
    return generate(SECTION_SYSTEM, user, num_predict=round(tokens * 0.3) + 100)


def final_num_predict():
    return FINAL_CAP.get(current_model(), FINAL_NUM_PREDICT)


def summarize_final(text):
    user = f"Write a summary of about {FINAL_WORDS} words of the following text.\n\n{text}"
    return generate(FINAL_SYSTEM, user, final_num_predict())


def reduce_summaries(parts, budget=INPUT_BUDGET):
    """Reduce step. If the summaries do not fit together, condense them in groups first.

    budget is only lowered by reduce_overflow_demo.py to force the extra rounds."""
    rounds = []
    while sum(part["output_tokens"] for part in parts) > budget:
        before = sum(part["output_tokens"] for part in parts)
        # groups get 80% of the budget, because a short last group joins the one before it
        groups = make_chunks([p["text"] for p in parts], [p["output_tokens"] for p in parts],
                             int(budget * 0.8))
        parts = [summarize_section(group["text"], group["tokens"]) for group in groups]
        rounds.append(parts)
        if sum(part["output_tokens"] for part in parts) >= before:
            raise SystemExit("The summaries do not get shorter, so the extra rounds would never end")
    combined = "\n\n".join(part["text"] for part in parts)  # document order is kept
    return summarize_final(combined), rounds


def run_settings():
    """Details needed to reproduce the run."""
    version = subprocess.run(["ollama", "--version"], capture_output=True, text=True, timeout=15)
    return {
        "model": current_model(),
        "quantization": ollama.show(current_model())["details"]["quantization_level"],
        **MODEL_OPTIONS.get(current_model(), {}),
        **thinking_off(),
        "ollama_version": (version.stdout + version.stderr).strip(),
        "temperature": TEMPERATURE, "seed": SEED, "num_ctx": NUM_CTX,
        "final_words": FINAL_WORDS, "final_num_predict": final_num_predict(),
        "input_budget": INPUT_BUDGET, "map_words_per_token": MAP_WORDS_PER_TOKEN,
        "section_system": SECTION_SYSTEM, "final_system": FINAL_SYSTEM,
    }


def show(label, result):
    warning = "  (CUT OFF)" if result["cut_off"] else ""
    print(f"{label}: {result['prompt_tokens']} in, {result['output_tokens']} out, "
          f"{result['seconds']} s{warning}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--id", type=int, help="document id (default: first document of the split)")
    parser.add_argument("--size", type=int, default=2000, help="token budget of a chunk")
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    use_model(args.model)

    docs = read_docs(args.split)
    doc = next((d for d in docs if args.id in (None, d["id"])), None)
    if doc is None:
        raise SystemExit(f"No document {args.id}. Available: {[d['id'] for d in docs]}")

    print(f"Document {doc['id']}: counting sentence tokens...")
    sentences = split_sentences(doc["report"])
    extra = special_tokens()
    counts = [raw_count(sentence) - extra for sentence in sentences]
    chunks = make_chunks(sentences, counts, args.size)
    beginning = make_chunks(sentences, counts, INPUT_BUDGET)[0]  # baseline: first sentences only

    settings = run_settings()
    generate(FINAL_SYSTEM, "Hello.", 1)  # warm-up: model loading is kept out of the timing

    print(f"Map: {len(chunks)} chunks of up to {args.size} tokens")
    section_summaries = []
    for number, chunk in enumerate(chunks, 1):
        section_summaries.append(summarize_section(chunk["text"], chunk["tokens"]))
        show(f"  chunk {number}/{len(chunks)}", section_summaries[-1])

    final, rounds = reduce_summaries(section_summaries)
    show(f"Reduce ({len(rounds)} extra rounds)", final)
    baseline = summarize_final(beginning["text"])
    show(f"Baseline (first {beginning['sentences']} of {len(sentences)} sentences)", baseline)

    result = {
        "doc_id": doc["id"], "split": args.split, "chunk_size": args.size, "settings": settings,
        "chunks": [{"tokens": c["tokens"], "sentences": c["sentences"]} for c in chunks],
        "map": section_summaries, "reduce_rounds": rounds, "final": final,
        "baseline": {"input_tokens": beginning["tokens"], "sentences": beginning["sentences"], **baseline},
    }
    # changed settings or prompts give a new file name, so earlier runs are not overwritten
    tag = hashlib.sha1(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:6]
    path = OUT_DIR / f"{args.split}_{doc['id']}_size{args.size}{model_suffix()}_{tag}.json"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nFINAL SUMMARY\n{final['text']}\n\nBASELINE SUMMARY\n{baseline['text']}\n\nSaved {path}")


if __name__ == "__main__":
    main()
