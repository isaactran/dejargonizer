import json
import sys

import torch

from src.evaluate import average, main, readability_scores, similarity_scores
from tests.test_tokenizer_utils import FAKE_PAIRS
from tests.test_translate import make_checkpoint


class FakeBertScorer:
    def score(self, outputs, references):
        return torch.tensor([0.5]), torch.tensor([0.6]), torch.tensor([0.7])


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


def test_similarity_with_bertscore():
    scores = similarity_scores("The server is slow.", "The server is slow.", FakeBertScorer())

    assert round(scores["bertscore_precision"], 4) == 0.5
    assert round(scores["bertscore_recall"], 4) == 0.6
    assert round(scores["bertscore_f1"], 4) == 0.7


def test_average():
    result = average([{"chrf": 10.0, "bleu": 0.0}, {"chrf": 30.0, "bleu": 4.0}])

    assert result == {"chrf": 20.0, "bleu": 2.0}


def test_command_saves_summary_and_predictions(tmp_path, monkeypatch):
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
        ],
    )

    main()

    summary = (results_dir / "evaluation_pairs_summary.txt").read_text(encoding="utf-8")
    predictions = (results_dir / "evaluation_pairs_predictions.csv").read_text(encoding="utf-8")
    assert "Pairs scored: 3" in summary
    assert "chrf" in summary
    assert predictions.splitlines()[0].startswith("source,target,prediction")
    assert len(predictions.splitlines()) == 4
