import json
import src.train as train_module
from src.checkpoint import load_checkpoint
from src.tokenizer_utils import train_tokenizer
from tests.test_tokenizer_utils import FAKE_PAIRS
from src.train import train_model
import math

import torch

from src.decoder import Decoder
from src.encoder import Encoder
from src.train import (
    compute_loss,
    shift_target,
    train_step,
    make_dataloader,
    evaluate_loss,
)
from src.transformer import Seq2SeqTransformer
from src import config

PAD_ID = 0
BOS_ID = 2
EOS_ID = 3
VOCAB_SIZE = 50


def make_model():
    return Seq2SeqTransformer(
        VOCAB_SIZE, PAD_ID, Encoder(VOCAB_SIZE), Decoder(VOCAB_SIZE)
    )


def make_batch():
    src_tokens = torch.tensor(
        [
            [10, 11, 12, 13, EOS_ID],
            [14, 15, EOS_ID, PAD_ID, PAD_ID],
        ]
    )
    tgt_tokens = torch.tensor(
        [
            [BOS_ID, 20, 21, 22, EOS_ID],
            [BOS_ID, 23, EOS_ID, PAD_ID, PAD_ID],
        ]
    )
    return src_tokens, tgt_tokens


def test_shift_target():
    # BOS the server is slow EOS
    tgt_tokens = torch.tensor([[BOS_ID, 20, 21, 22, 23, EOS_ID]])

    tgt_input_tokens, tgt_output_tokens = shift_target(tgt_tokens)

    assert tgt_input_tokens.tolist() == [[BOS_ID, 20, 21, 22, 23]]
    assert tgt_output_tokens.tolist() == [[20, 21, 22, 23, EOS_ID]]


def test_compute_loss_ignores_pad():
    tgt_output_tokens = torch.tensor([[5, 6, PAD_ID]])
    logits = torch.randn(1, 3, VOCAB_SIZE)
    changed_logits = logits.clone()
    changed_logits[0, 2] = torch.randn(VOCAB_SIZE)

    loss = compute_loss(logits, tgt_output_tokens, PAD_ID)
    changed_loss = compute_loss(changed_logits, tgt_output_tokens, PAD_ID)

    assert torch.isclose(loss, changed_loss)


def test_compute_loss_is_small_for_correct_guesses():
    tgt_output_tokens = torch.tensor([[5, 6, 7]])
    confident_logits = torch.full((1, 3, VOCAB_SIZE), -10.0)
    confident_logits[0, 0, 5] = 10.0
    confident_logits[0, 1, 6] = 10.0
    confident_logits[0, 2, 7] = 10.0

    loss = compute_loss(confident_logits, tgt_output_tokens, PAD_ID)

    assert loss.item() < 0.01


def test_train_step_updates_weights():
    torch.manual_seed(0)
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    src_tokens, tgt_tokens = make_batch()
    weights_before = model.output_projection.weight.detach().clone()

    loss = train_step(model, optimizer, src_tokens, tgt_tokens, PAD_ID)

    assert math.isfinite(loss)
    for parameter in model.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()
    assert not torch.equal(weights_before, model.output_projection.weight)


def test_make_dataloader_batches(monkeypatch):
    monkeypatch.setattr(config, "batch_size", 2)
    encoded_pairs = [
        ([10, 11, EOS_ID], [BOS_ID, 20, EOS_ID]),
        ([12, EOS_ID], [BOS_ID, 21, 22, EOS_ID]),
        ([13, 14, 15, EOS_ID], [BOS_ID, 23, EOS_ID]),
        ([16, EOS_ID], [BOS_ID, 24, EOS_ID]),
        ([17, 18, EOS_ID], [BOS_ID, 25, 26, EOS_ID]),
    ]

    batches = list(make_dataloader(encoded_pairs, PAD_ID, shuffle=False))

    assert len(batches) == 3
    src_tokens, tgt_tokens = batches[0]
    assert src_tokens.shape == (2, 3)
    assert tgt_tokens.shape == (2, 4)
    assert src_tokens.dtype == torch.long
    assert batches[-1][0].shape[0] == 1


def test_evaluate_loss_does_not_change_weights():
    model = make_model()
    weights_before = model.output_projection.weight.clone()

    dataloader = [make_batch()]
    loss = evaluate_loss(model, dataloader, PAD_ID)

    assert math.isfinite(loss)
    assert torch.equal(weights_before, model.output_projection.weight)
    assert not model.training


def write_training_files(tmp_path):
    train_path = tmp_path / "train.jsonl"
    validation_path = tmp_path / "validation.jsonl"

    with open(validation_path, "w", encoding="utf-8") as f:
        for pair in FAKE_PAIRS[:8]:
            f.write(json.dumps(pair) + "\n")

    with open(train_path, "w", encoding="utf-8") as f:
        for pair in FAKE_PAIRS[8:]:
            f.write(json.dumps(pair) + "\n")

    train_tokenizer(str(train_path), str(tmp_path / "tokenizer"), vocab_size=4000)
    return str(train_path), str(validation_path), str(tmp_path / "tokenizer.model")


def test_train_model_saves_checkpoint_and_log(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "num_epochs", 2)
    train_path, validation_path, tokenizer_path = write_training_files(tmp_path)
    log_path = tmp_path / "results" / "log.csv"

    train_model(
        train_path,
        validation_path,
        tokenizer_path,
        str(tmp_path / "checkpoints"),
        str(log_path),
    )

    lines = log_path.read_text().splitlines()

    assert lines[0] == "epoch,train_loss,val_loss"
    assert len(lines) == 3

    _, _, info = load_checkpoint(str(tmp_path / "checkpoints"))
    assert info["training"]["epoch"] in (1, 2)


def test_train_model_stops_early(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "num_epochs", 10)
    monkeypatch.setattr(config, "patience", 2)

    # Replace evaluate_loss returns with fake losses
    fake_losses = iter([3.0, 2.0, 2.5, 2.6, 2.7, 2.8])
    monkeypatch.setattr(train_module, "evaluate_loss", lambda *args: next(fake_losses))

    train_path, validation_path, tokenizer_path = write_training_files(tmp_path)
    log_path = tmp_path / "results" / "log.csv"

    best = train_model(
        train_path,
        validation_path,
        tokenizer_path,
        str(tmp_path / "checkpoints"),
        str(log_path),
    )
    lines = log_path.read_text().splitlines()

    assert len(lines) == 5
    assert best == 2.0
    _, _, info = load_checkpoint(str(tmp_path / "checkpoints"))
    assert info["training"]["epoch"] == 2
