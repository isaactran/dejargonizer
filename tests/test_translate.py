import sys

import pytest
import torch

from src.checkpoint import save_checkpoint
from src.decoder import Decoder
from src.encoder import Encoder
from src.tokenizer_utils import get_vocab_info
from src.translate import greedy_decode, main
from src.transformer import Seq2SeqTransformer
from tests.test_tokenizer_utils import make_tokenizer


def make_model(tokenizer):
    info = get_vocab_info(tokenizer)
    return Seq2SeqTransformer(
        info["vocab_size"],
        info["pad_id"],
        Encoder(info["vocab_size"]),
        Decoder(info["vocab_size"]),
    )


def test_greedy_decode_returns_text(tmp_path):
    tokenizer = make_tokenizer(tmp_path)
    model = make_model(tokenizer)

    result = greedy_decode(model, tokenizer, "The server is experiencing elevated latency.")

    assert isinstance(result, str)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_greedy_decode_on_gpu(tmp_path):
    tokenizer = make_tokenizer(tmp_path)
    model = make_model(tokenizer).to("cuda")

    result = greedy_decode(model, tokenizer, "The server is experiencing elevated latency.")

    assert isinstance(result, str)


def make_checkpoint(tmp_path):
    tokenizer = make_tokenizer(tmp_path)
    model = make_model(tokenizer)
    checkpoint_dir = tmp_path / "checkpoints"
    save_checkpoint(
        model,
        str(tmp_path / "tokenizer.model"),
        get_vocab_info(tokenizer),
        {"epoch": 0},
        str(checkpoint_dir),
    )
    return str(checkpoint_dir)


def test_command_with_sentence(tmp_path, monkeypatch, capsys):
    checkpoint_dir = make_checkpoint(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["translate", "The server is experiencing elevated latency.", "--checkpoint_dir", checkpoint_dir],
    )

    main()

    printed_lines = capsys.readouterr().out.splitlines()
    assert len(printed_lines) == 1


def test_command_typing_sentences(tmp_path, monkeypatch, capsys):
    checkpoint_dir = make_checkpoint(tmp_path)
    monkeypatch.setattr(sys, "argv", ["translate", "--checkpoint_dir", checkpoint_dir])
    typed = iter(["The server is experiencing elevated latency.", "The model overfits.", ""])
    monkeypatch.setattr("builtins.input", lambda prompt: next(typed))

    main()

    printed_lines = capsys.readouterr().out.splitlines()
    assert printed_lines[0].startswith("Type a sentence")
    assert len(printed_lines) == 3
