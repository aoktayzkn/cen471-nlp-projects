"""Show the extra Reduce rounds that run when the section summaries do not fit together (question F4).

In the real runs the summaries always fit, so the extra rounds never ran. This script takes the saved
section summaries of one run and lowers the input budget on purpose, which forces the rounds.
It is a simulation: the document itself is not made longer.

Run from the repository root:
    python project_3_summarization/src/reduce_overflow_demo.py
    python project_3_summarization/src/reduce_overflow_demo.py --budget 600
"""
import argparse
import json
from pathlib import Path

from summarize import INPUT_BUDGET, generate, reduce_summaries, FINAL_SYSTEM
from token_count import use_model

RESULTS = Path("project_3_summarization/results/reduce_overflow_demo.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="project_3_summarization/data/outputs/test_656_size1000_efa128.json",
                        help="saved run whose section summaries are reduced again")
    parser.add_argument("--budget", type=int, default=800, help="lowered input budget in tokens")
    args = parser.parse_args()

    run = json.loads(Path(args.run).read_text(encoding="utf-8"))
    use_model(run["settings"]["model"])
    parts = run["map"]
    total = sum(part["output_tokens"] for part in parts)
    print(f"{len(parts)} section summaries, {total} tokens | real budget {INPUT_BUDGET}, "
          f"demo budget {args.budget}")
    if total <= args.budget:
        raise SystemExit("The summaries already fit into the demo budget, so choose a lower --budget")

    generate(FINAL_SYSTEM, "Hello.", 1)  # warm-up: model loading is kept out of the timing
    final, rounds = reduce_summaries(parts, args.budget)
    size = total
    for number, summaries in enumerate(rounds, 1):
        new_size = sum(part["output_tokens"] for part in summaries)
        print(f"Extra round {number}: {size} -> {new_size} tokens in {len(summaries)} summaries")
        size = new_size
    print(f"Final: {final['prompt_tokens']} tokens in, {final['output_tokens']} out, "
          f"{len(final['text'].split())} words, {final['seconds']} s"
          f"{'  (CUT OFF)' if final['cut_off'] else ''}")
    print(f"\n{final['text']}")
    RESULTS.write_text(json.dumps({"run": args.run, "budget": args.budget, "rounds": rounds,
                                   "final": final}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {RESULTS}")


if __name__ == "__main__":
    main()
