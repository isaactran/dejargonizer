import json
import sys

import torch

from src import evaluate
from src.evaluate import average, bertscore_scores, main, readability_scores, similarity_scores
from tests.test_tokenizer_utils import FAKE_PAIRS
from tests.test_translate import make_checkpoint


class FakeBertScorer:
    def score(self, outputs, references):
        count = len(outputs)
        return torch.full((count,), 0.5), torch.full((count,), 0.6), torch.full((count,), 0.7)


def test_readability_scores():
    scores = readability_scores("The server is slow.")

    assert set(scores) == {"reading_ease", "dale_chall"}


def test_similarity_identical_sentences_score_100():
    scores = similarity_scores("The server is slow.", "The server is slow.")

    assert round(scores["chrf"], 4) == 100
    assert round(scores["bleu"], 4) == 100


def test_similarity_different_sentences_score_low():
    scores = similarity_scores("Bananas are yellow.", "The server is slow.")

    assert scores["chrf"] < 30
    assert scores["bleu"] < 30


def test_bertscore_scores_one_result_per_sentence():
    scores = bertscore_scores(
        ["The server is slow.", "The model overfits."],
        ["The server is slow.", "The model memorizes."],
        FakeBertScorer(),
    )

    assert len(scores) == 2
    assert round(scores[1]["bertscore_precision"], 4) == 0.5
    assert round(scores[1]["bertscore_recall"], 4) == 0.6
    assert round(scores[1]["bertscore_f1"], 4) == 0.7


def test_average():
    result = average([{"chrf": 10.0, "bleu": 0.0}, {"chrf": 30.0, "bleu": 4.0}])

    assert result == {"chrf": 20.0, "bleu": 2.0}


def run_command(tmp_path, monkeypatch, extra_args=()):
    checkpoint_dir = make_checkpoint(tmp_path)
    data_path = tmp_path / "pairs.jsonl"
    with open(data_path, "w", encoding="utf-8") as f:
        for pair in FAKE_PAIRS[:3]:
            f.write(json.dumps(pair) + "\n")
    results_dir = tmp_path / "results"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate",
            str(data_path),
            "--checkpoint_dir",
            checkpoint_dir,
            "--results_dir",
            str(results_dir),
            *extra_args,
        ],
    )

    main()
    return results_dir


def test_command_with_bertscore(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "load_bertscorer", FakeBertScorer)

    results_dir = run_command(tmp_path, monkeypatch, ["--bertscore"])

    summary = (results_dir / "evaluation_pairs_summary.txt").read_text(encoding="utf-8")
    predictions = (results_dir / "evaluation_pairs_predictions.csv").read_text(encoding="utf-8")
    assert "bertscore_f1" in summary
    assert predictions.splitlines()[0].endswith("bertscore_f1")


def test_command_saves_summary_and_predictions(tmp_path, monkeypatch):
    results_dir = run_command(tmp_path, monkeypatch)

    summary = (results_dir / "evaluation_pairs_summary.txt").read_text(encoding="utf-8")
    predictions = (results_dir / "evaluation_pairs_predictions.csv").read_text(encoding="utf-8")
    assert "Pairs scored: 3" in summary
    assert "chrf" in summary
    assert predictions.splitlines()[0].startswith("source,target,prediction")
    assert len(predictions.splitlines()) == 4
