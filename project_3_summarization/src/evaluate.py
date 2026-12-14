"""Score the pipeline and the truncated baseline against the human-written summary with ROUGE.

Run from the repository root:
    python project_3_summarization/src/evaluate.py               (validation runs)
    python project_3_summarization/src/evaluate.py --split test
"""
import argparse
import csv
import json
from pathlib import Path

from rouge_score import rouge_scorer

DATA_DIR = Path("project_3_summarization/data/raw")
OUT_DIR = Path("project_3_summarization/data/outputs")
RESULTS_DIR = Path("project_3_summarization/results")
METRICS = ["rouge1", "rouge2", "rougeL"]


def score(scorer, reference, summary):
    """Precision, recall and F1 of one summary for every ROUGE variant."""
    result = scorer.score(reference, summary)  # the reference comes first
    values = {}
    for metric in METRICS:
        values[f"{metric}_p"] = round(100 * result[metric].precision, 2)
        values[f"{metric}_r"] = round(100 * result[metric].recall, 2)
        values[f"{metric}_f1"] = round(100 * result[metric].fmeasure, 2)
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()

    with (DATA_DIR / f"{args.split}.jsonl").open(encoding="utf-8") as f:
        references = {doc["id"]: doc["summary"] for doc in map(json.loads, f)}
    scorer = rouge_scorer.RougeScorer(METRICS, use_stemmer=True)  # "loans" matches "loan"

    rows = []
    for path in sorted(OUT_DIR.glob(f"{args.split}_*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        for system, key in (("map_reduce", "final"), ("baseline", "baseline")):
            summary = run[key]["text"]
            rows.append({
                "model": run["settings"]["model"],
                "doc_id": run["doc_id"],
                "chunk_size": run["chunk_size"],
                "map_words_per_token": run["settings"]["map_words_per_token"],
                "final_words": run["settings"]["final_words"],
                "system": system,
                "words": len(summary.split()),
                "cut_off": run[key]["cut_off"],
                **score(scorer, references[run["doc_id"]], summary),
            })
    if not rows:
        raise SystemExit(f"No {args.split} outputs in {OUT_DIR}. Run summarize.py first.")

    print("model        doc  size  map   words  system      len | R1 R/F1     | R2 R/F1     | RL R/F1")
    for r in rows:
        scores = " | ".join(f"{r[m + '_r']:5.1f}/{r[m + '_f1']:5.1f}" for m in METRICS)
        print(f"{r['model']:<12} {r['doc_id']:<4} {r['chunk_size']:<5} {r['map_words_per_token']:<5} "
              f"{r['final_words']:<6} {r['system']:<10} {r['words']:>4} | {scores}"
              f"{'  CUT OFF' if r['cut_off'] else ''}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"rouge_{args.split}.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
