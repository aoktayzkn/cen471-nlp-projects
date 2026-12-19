"""Stream GovReport and save seeded samples of long reports with their human-written summaries.

val.jsonl  <- validation split: prompt and chunk-size tuning
test.jsonl <- test split: final experiments only (the first line is the main document)

Run from the repository root:
    python project_3_summarization/src/data_loader.py
"""
import json
import random
import re
from pathlib import Path

from datasets import load_dataset

DATASET = "ccdv/govreport-summarization"
REVISION = "4e21184e01ae8017e2c036e180fe5e541fef60a0"  # fixed dataset commit
SEED = 42
SIZES = {"val": ("validation", 1), "test": ("test", 5)}
MIN_WORDS, MAX_WORDS = 9000, 15000  # report length filter (state this in the report)
OUTPUT_DIR = Path("project_3_summarization/data/raw")

# Some reports hold UTF-8 bytes that were read as Latin-1 (a section sign shows up as two characters).
# This matches only character runs that have the shape of one UTF-8 byte sequence.
BROKEN = re.compile("[\xc2-\xdf][\x80-\xbf]|[\xe0-\xef][\x80-\xbf]{2}|[\xf0-\xf4][\x80-\xbf]{3}")


def repair(text):
    """Re-read each broken run as UTF-8 and leave all other characters untouched."""
    def decode(match):
        try:
            return match.group().encode("latin-1").decode("utf-8")
        except UnicodeDecodeError:
            return match.group()
    return BROKEN.sub(decode, text)


def select(rows, n, seed=SEED):
    """Keep reports inside the length range, then take a seeded random sample."""
    pool = []
    for index, row in enumerate(rows):
        report, summary = repair(row["report"]).strip(), repair(row["summary"]).strip()
        if summary and MIN_WORDS <= len(report.split()) <= MAX_WORDS:
            pool.append({"id": index, "report": report, "summary": summary})
    if len(pool) < n:
        raise ValueError(f"Only {len(pool)} usable reports, {n} requested")
    print(f"{len(pool)} reports have {MIN_WORDS}-{MAX_WORDS} words")
    # not sorted afterwards, so the main document (first line) is a random choice too
    return random.Random(seed).sample(pool, n)


def describe(item):
    """Sizes of one document; the line count shows whether paragraph breaks survived."""
    lines = [line for line in item["report"].split("\n") if line.strip()]
    longest = max(len(line.split()) for line in lines)
    return (f"{item['id']}: report {len(item['report'].split())} words, "
            f"{len(lines)} non-empty lines (longest {longest} words), "
            f"summary {len(item['summary'].split())} words")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, (split, n) in SIZES.items():
        print(f"Streaming the {split} split from Hugging Face...")
        rows = load_dataset(DATASET, split=split, revision=REVISION, streaming=True)
        sample = select(rows, n)
        path = OUTPUT_DIR / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for item in sample:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                print("  " + describe(item))
        print(f"Saved {len(sample)} reports to: {path}")


if __name__ == "__main__":
    main()
