import argparse
import csv
import os
import time

import textstat
from sacrebleu.metrics import BLEU, CHRF

from src.checkpoint import load_checkpoint
from src.dataset import read_jsonl
from src.translate import greedy_decode

# Same settings as the pretrained team's score_data.py, so both models are scored the same way.
BLEU_METRIC = BLEU(effective_order=True)
CHRF_METRIC = CHRF()

NUM_MISTAKES_TO_SHOW = 5


def load_bertscorer():
    from bert_score import BERTScorer

    return BERTScorer(lang="en", rescale_with_baseline=True)


def readability_scores(text):
    return {
        "reading_ease": textstat.flesch_reading_ease(text),
        "dale_chall": textstat.dale_chall_readability_score(text),
    }


def similarity_scores(output, reference):
    return {
        "chrf": CHRF_METRIC.sentence_score(output, [reference]).score,
        "bleu": BLEU_METRIC.sentence_score(output, [reference]).score,
    }


def bertscore_scores(outputs, references, bertscorer):
    # Scoring all sentences in one call lets BERTScore run them in batches, which is much faster.
    precision, recall, f1 = bertscorer.score(outputs, references)
    return [
        {
            "bertscore_precision": p.item(),
            "bertscore_recall": r.item(),
            "bertscore_f1": f.item(),
        }
        for p, r, f in zip(precision, recall, f1)
    ]


def average(score_list):
    return {key: sum(scores[key] for scores in score_list) / len(score_list) for key in score_list[0]}


def evaluate_pairs(model, tokenizer, pairs, bertscorer=None):
    rows = []
    for pair in pairs:
        prediction = greedy_decode(model, tokenizer, pair["source"])
        rows.append(
            {
                "source": pair["source"],
                "target": pair["target"],
                "prediction": prediction,
                "model": {
                    **readability_scores(prediction),
                    **similarity_scores(prediction, pair["target"]),
                },
                "copy_input": {
                    **readability_scores(pair["source"]),
                    **similarity_scores(pair["source"], pair["target"]),
                },
                "reference": readability_scores(pair["target"]),
            }
        )

    if bertscorer is not None:
        references = [row["target"] for row in rows]
        model_scores = bertscore_scores([row["prediction"] for row in rows], references, bertscorer)
        copy_scores = bertscore_scores([row["source"] for row in rows], references, bertscorer)
        for row, model_score, copy_score in zip(rows, model_scores, copy_scores):
            row["model"].update(model_score)
            row["copy_input"].update(copy_score)
    return rows


def write_predictions(rows, path):
    score_names = list(rows[0]["model"])
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "target", "prediction"] + score_names)
        for row in rows:
            writer.writerow(
                [row["source"], row["target"], row["prediction"]]
                + [round(row["model"][name], 4) for name in score_names]
            )


def make_summary(rows, data_path, info, seconds):
    model_avg = average([row["model"] for row in rows])
    copy_avg = average([row["copy_input"] for row in rows])
    reference_avg = average([row["reference"] for row in rows])

    lines = [
        f"Data file: {data_path}",
        f"Pairs scored: {len(rows)}",
        f"Checkpoint: epoch {info['training'].get('epoch')}, val_loss {info['training'].get('val_loss')}",
        f"Runtime: {seconds:.1f} seconds total, {seconds / len(rows):.3f} seconds per pair",
        "",
        "Readability (higher reading_ease = easier, lower dale_chall = easier)",
        f"{'metric':<15}{'original':>12}{'reference':>12}{'model':>12}",
    ]
    for name in ("reading_ease", "dale_chall"):
        lines.append(
            f"{name:<15}{copy_avg[name]:>12.4f}{reference_avg[name]:>12.4f}{model_avg[name]:>12.4f}"
        )

    lines.append("")
    lines.append("Similarity to the reference (higher = closer)")
    lines.append(f"{'metric':<22}{'copy input':>12}{'model':>12}")
    for name in model_avg:
        if name not in ("reading_ease", "dale_chall"):
            lines.append(f"{name:<22}{copy_avg[name]:>12.4f}{model_avg[name]:>12.4f}")

    lines.append("")
    lines.append(f"Worst {NUM_MISTAKES_TO_SHOW} predictions by chrF:")
    for row in sorted(rows, key=lambda row: row["model"]["chrf"])[:NUM_MISTAKES_TO_SHOW]:
        lines.append("")
        lines.append(f"source:     {row['source']}")
        lines.append(f"reference:  {row['target']}")
        lines.append(f"prediction: {row['prediction']}")
        lines.append(f"chrF: {row['model']['chrf']:.2f}")

    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Score a checkpoint on a file of sentence pairs.")
    parser.add_argument("data_path", help="JSONL file of source/target pairs to score")
    parser.add_argument("--checkpoint_dir", default="checkpoints")
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--limit", type=int, default=0, help="only score the first N pairs (0 = all)")
    parser.add_argument(
        "--bertscore",
        action="store_true",
        help="also compute BERTScore (needs: pip install bert-score)",
    )
    args = parser.parse_args()

    bertscorer = load_bertscorer() if args.bertscore else None
    model, tokenizer, info = load_checkpoint(args.checkpoint_dir, device="cpu")

    pairs = read_jsonl(args.data_path)
    if args.limit:
        pairs = pairs[: args.limit]

    start_time = time.time()
    rows = evaluate_pairs(model, tokenizer, pairs, bertscorer)
    seconds = time.time() - start_time

    summary = make_summary(rows, args.data_path, info, seconds)
    print(summary)

    os.makedirs(args.results_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(args.data_path))[0]
    summary_path = os.path.join(args.results_dir, f"evaluation_{name}_summary.txt")
    predictions_path = os.path.join(args.results_dir, f"evaluation_{name}_predictions.csv")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary)
    write_predictions(rows, predictions_path)
    print(f"Saved {summary_path} and {predictions_path}")


if __name__ == "__main__":
    main()
