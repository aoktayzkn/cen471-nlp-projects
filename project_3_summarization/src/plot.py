"""Bar charts that compare the models on the test documents: ROUGE, running time and key facts.

Run from the repository root (after evaluate.py --split test):
    python project_3_summarization/src/plot.py
"""
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save to files, no window needed
import matplotlib.pyplot as plt

from token_count import MODEL

OUT_DIR = Path("project_3_summarization/data/outputs")
RESULTS_DIR = Path("project_3_summarization/results")
FIGURE_DIR = RESULTS_DIR / "figures"
SYSTEMS = ["Map-Reduce 2000", "Map-Reduce 1000", "Baseline"]
COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]  # distinguishable with colour blindness


def mean(values):
    return sum(values) / len(values)


def rouge_values():
    """{metric: {(model, system): [F1 of each test document]}} from evaluate.py's table."""
    with (RESULTS_DIR / "rouge_test.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    values = {"rouge1": {}, "rouge2": {}, "rougeL": {}}
    for row in rows:
        if row["system"] == "baseline" and row["chunk_size"] != "2000":
            continue  # the baseline does not depend on the chunk size: count it once
        system = "Baseline" if row["system"] == "baseline" else f"Map-Reduce {row['chunk_size']}"
        for metric in values:
            values[metric].setdefault((row["model"], system), []).append(float(row[metric + "_f1"]))
    return values


def time_values():
    """{(model, system): [seconds per test document]} from the saved runs."""
    values = {}
    for path in sorted(OUT_DIR.glob("test_*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        model = run["settings"]["model"]
        calls = run["map"] + [c for r in run["reduce_rounds"] for c in r] + [run["final"]]
        values.setdefault((model, f"Map-Reduce {run['chunk_size']}"), []).append(
            sum(call["seconds"] for call in calls))
        if run["chunk_size"] == 2000:
            values.setdefault((model, "Baseline"), []).append(run["baseline"]["seconds"])
    return values


def grouped_bars(axis, values, models):
    """One group per system, one bar per model, each bar labelled with its mean."""
    width = 0.8 / len(models)
    for index, model in enumerate(models):
        positions = [x - 0.4 + width * (index + 0.5) for x in range(len(SYSTEMS))]
        heights = [mean(values[(model, s)]) if (model, s) in values else 0 for s in SYSTEMS]
        bars = axis.bar(positions, heights, width, label=model, color=COLORS[index])
        axis.bar_label(bars, fmt="%.1f", fontsize=6.3, padding=1.5)
    axis.set_xticks(range(len(SYSTEMS)), [s.replace(" ", "\n") for s in SYSTEMS], fontsize=8)
    axis.margins(y=0.15)
    axis.spines[["top", "right"]].set_visible(False)


def save(figure, name):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_DIR / name, dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved {FIGURE_DIR / name}")


def plot_rouge(models):
    values = rouge_values()
    figure, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for axis, (metric, title) in zip(axes, [("rouge1", "ROUGE-1"), ("rouge2", "ROUGE-2"),
                                            ("rougeL", "ROUGE-L")]):
        grouped_bars(axis, values[metric], models)
        axis.set_title(title)
    axes[0].set_ylabel("Mean F1 over the test documents")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
                  ncol=len(models), bbox_to_anchor=(0.5, 1.08), frameon=False)
    save(figure, "rouge_by_model.png")


def plot_time(models):
    figure, axis = plt.subplots(figsize=(6, 3.2))
    grouped_bars(axis, time_values(), models)
    axis.set_ylabel("Mean seconds per document")
    axis.legend(frameon=False)
    save(figure, "time_by_model.png")


def plot_key_facts():
    """Stacked bars of the hand-checked facts; columns that are not filled in yet are skipped."""
    path = RESULTS_DIR / "key_facts.csv"
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    columns = {}
    for column in rows[0]:
        match = re.fullmatch(r"(map_reduce_(\d+)|baseline)(?:_(.+))?", column)
        if match and all(row[column] for row in rows):
            system = f"Map-Reduce {match[2]}" if match[2] else "Baseline"
            model = match[3] or MODEL.replace(":", "-")
            columns[f"{model}\n{system}"] = [row[column] for row in rows]

    figure, axis = plt.subplots(figsize=(1.4 * len(columns) + 1, 3.4))
    bottom = [0] * len(columns)
    for verdict, label, color in [("yes", "correct", "#009E73"), ("wrong", "wrong", "#D55E00"),
                                  ("no", "missing", "#D9D9D9")]:
        counts = [values.count(verdict) for values in columns.values()]
        bars = axis.bar(list(columns), counts, bottom=bottom, label=label, color=color)
        axis.bar_label(bars, labels=[str(c) if c else "" for c in counts], label_type="center", fontsize=8)
        bottom = [b + c for b, c in zip(bottom, counts)]
    axis.tick_params(axis="x", labelsize=8)
    axis.set_ylabel(f"Key facts of the main document (of {len(rows)})")
    axis.legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
    axis.spines[["top", "right"]].set_visible(False)
    save(figure, "key_facts.png")


def main():
    found = {model for model, _ in time_values()}
    models = sorted(found, key=lambda m: (m != MODEL, m))  # main model first
    plot_rouge(models)
    plot_time(models)
    plot_key_facts()


if __name__ == "__main__":
    main()
