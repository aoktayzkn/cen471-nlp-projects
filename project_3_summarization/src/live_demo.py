"""Live test for the video: token count, then Map-Reduce on one part of a document at two chunk sizes.

Run from the repository root:
    python project_3_summarization/src/live_demo.py
    python project_3_summarization/src/live_demo.py --start 0.4    (a part from the middle)
"""
import argparse

from rouge_score import rouge_scorer

from chunker import make_chunks
from evaluate import METRICS, score
from summarize import FINAL_SYSTEM, generate, reduce_summaries, run_settings, summarize_section
from token_count import MODEL, NUM_CTX, raw_count, read_docs, special_tokens, split_sentences, use_model

PART_TOKENS = 6000  # enough for at least 3 chunks of 2000 tokens
SIZES = [2000, 1000]


def take_part(sentences, counts, start):
    """Whole sentences from the given position (0 = beginning) up to about PART_TOKENS tokens."""
    target, passed, first = start * sum(counts), 0, 0
    while passed < target:
        passed += counts[first]
        first += 1
    length = make_chunks(sentences[first:], counts[first:], PART_TOKENS)[0]["sentences"]
    return sentences[first:first + length], counts[first:first + length]


def run_pipeline(chunks, size):
    print(f"\n{'=' * 70}\nCHUNK SIZE {size}: {len(chunks)} chunks "
          f"({', '.join(str(c['tokens']) for c in chunks)} tokens)")
    summaries = []
    for number, chunk in enumerate(chunks, 1):
        summaries.append(summarize_section(chunk["text"], chunk["tokens"]))
        print(f"\n--- Map {number}/{len(chunks)} ({summaries[-1]['seconds']} s)\n{summaries[-1]['text']}")
    final, rounds = reduce_summaries(summaries)
    print(f"\n--- FINAL SUMMARY ({len(rounds)} extra reduce rounds, {final['seconds']} s)\n{final['text']}")
    return final["text"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--id", type=int, help="document id (default: first document of the split)")
    parser.add_argument("--start", type=float, default=0.0, help="where the part begins, 0 to 0.6")
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    use_model(args.model)
    if not 0 <= args.start <= 0.6:
        raise SystemExit("--start must be between 0 and 0.6, so that the part is long enough")

    docs = read_docs(args.split)
    doc = next((d for d in docs if args.id in (None, d["id"])), None)
    if doc is None:
        raise SystemExit(f"No document {args.id}. Available: {[d['id'] for d in docs]}")

    extra = special_tokens()
    total = raw_count(doc["report"]) - extra
    settings = run_settings()
    print(f"{settings['model']} ({settings['quantization']}), temperature {settings['temperature']}, "
          f"seed {settings['seed']}")
    print(f"Document {doc['id']}: {total} tokens | num_ctx = {NUM_CTX} | "
          f"{total / NUM_CTX:.2f} times the context window")

    print("Counting sentence tokens...")
    sentences = split_sentences(doc["report"])
    counts = [raw_count(sentence) - extra for sentence in sentences]
    part, part_counts = take_part(sentences, counts, args.start)
    print(f"Part used in this demo: {len(part)} sentences, {sum(part_counts)} tokens, "
          f"starting at {args.start:.0%} of the document")

    generate(FINAL_SYSTEM, "Hello.", 1)  # warm-up: model loading is kept out of the timing
    finals = {size: run_pipeline(make_chunks(part, part_counts, size), size) for size in SIZES}

    scorer = rouge_scorer.RougeScorer(METRICS, use_stemmer=True)
    print(f"\n{'=' * 70}\nROUGE against the reference summary of the WHOLE report, so recall is low;")
    print("compare the two chunk sizes with each other.\n")
    print("size  words | " + " | ".join(f"{m:^17}" for m in METRICS))
    print("            | " + " | ".join(f"{'P':>5} {'R':>5} {'F1':>5}" for m in METRICS))
    for size, text in finals.items():
        s = score(scorer, doc["summary"], text)
        cells = " | ".join(f"{s[m + '_p']:5.1f} {s[m + '_r']:5.1f} {s[m + '_f1']:5.1f}" for m in METRICS)
        print(f"{size:<5} {len(text.split()):>5} | {cells}")


if __name__ == "__main__":
    main()
