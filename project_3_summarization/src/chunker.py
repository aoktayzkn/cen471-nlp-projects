"""Split a long document into chunks of whole sentences that stay inside a token budget.

Run from the repository root:
    python project_3_summarization/src/chunker.py --size 2000
    python project_3_summarization/src/chunker.py --size 1000
"""
import argparse

from token_count import MODEL, raw_count, read_docs, special_tokens, split_sentences, use_model

MIN_LAST_SHARE = 0.25  # a last chunk below this share of the budget joins the previous one


def make_chunks(sentences, counts, budget):
    """Greedy packing: add sentences in order until the next one would exceed the budget."""
    chunks, current, size = [], [], 0
    for sentence, tokens in zip(sentences, counts):
        if tokens > budget:
            raise ValueError(f"A sentence of {tokens} tokens does not fit a budget of {budget}")
        if current and size + tokens > budget:
            chunks.append({"text": " ".join(current), "sentences": len(current), "tokens": size})
            current, size = [], 0  # A1
        current.append(sentence)
        size += tokens
    if current:  # the last chunk is usually shorter than the budget
        last = {"text": " ".join(current), "sentences": len(current), "tokens": size}
        if chunks and size < MIN_LAST_SHARE * budget:
            # too little text to summarize on its own: the previous chunk may exceed the budget slightly
            previous = chunks.pop()
            last = {key: previous[key] + last[key] for key in ("sentences", "tokens")}
            last["text"] = previous["text"] + " " + " ".join(current)
        chunks.append(last)
    return chunks


def chunk_text(text, budget):
    """Split into sentences, count each one with the model's tokenizer and pack them."""
    sentences = split_sentences(text)
    extra = special_tokens()
    counts = [raw_count(sentence) - extra for sentence in sentences]
    return make_chunks(sentences, counts, budget)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--id", type=int, help="document id (default: first document of the split)")
    parser.add_argument("--size", type=int, default=2000, help="token budget of a chunk")
    parser.add_argument("--model", default=MODEL, help="model whose tokenizer counts the tokens")
    args = parser.parse_args()
    use_model(args.model)

    docs = read_docs(args.split)
    doc = next((d for d in docs if args.id in (None, d["id"])), None)
    if doc is None:
        raise SystemExit(f"No document {args.id}. Available: {[d['id'] for d in docs]}")

    chunks = chunk_text(doc["report"], args.size)
    print(f"Document {doc['id']}: {len(chunks)} chunks with a budget of {args.size} tokens")
    for number, chunk in enumerate(chunks, 1):
        print(f"{number:>3}. {chunk['tokens']:>5} tokens, {chunk['sentences']:>3} sentences | "
              f"starts: {chunk['text'][:60]!r}")


if __name__ == "__main__":
    main()
