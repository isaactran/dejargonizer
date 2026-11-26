import pytest
import torch

from src import config
from src.checkpoint import load_checkpoint, save_checkpoint

from src.decoder import Decoder
from src.encoder import Encoder
from src.tokenizer_utils import get_vocab_info
from src.transformer import Seq2SeqTransformer
from tests.test_tokenizer_utils import make_tokenizer

TRAINING_INFO = {"epoch": 3, "train_loss": 1.5, "val_loss": 2.0}


def save_small_checkpoint(tmp_path):
    tokenizer = make_tokenizer(tmp_path)
    vocab_info = get_vocab_info(tokenizer)
    model = Seq2SeqTransformer(
        vocab_info["vocab_size"],
        vocab_info["pad_id"],
        Encoder(vocab_info["vocab_size"]),
        Decoder(vocab_info["vocab_size"]),
    )
    checkpoint_dir = tmp_path / "checkpoints"
    save_checkpoint(
        model,
        str(tmp_path / "tokenizer.model"),
        vocab_info,
        TRAINING_INFO,
        str(checkpoint_dir),
    )

    return model, tokenizer, vocab_info, checkpoint_dir


def test_reloaded_model_gives_same_output(tmp_path):

    # create model in tmp_path
    model, _, _, checkpoint_dir = save_small_checkpoint(tmp_path)

    # load the model with checkpoint
    loaded, loaded_tokenizer, loaded_info = load_checkpoint(str(checkpoint_dir))

    model.eval()

    # fake source target pair
    src_tokens = torch.tensor([[10, 11, 12, 3]])
    tgt_input_tokens = torch.tensor([[2, 20, 21]])

    with torch.no_grad():
        expected = model(src_tokens, tgt_input_tokens)
        actual = loaded(src_tokens, tgt_input_tokens)

    assert torch.allclose(expected, actual)
    assert not loaded.training


def test_reloaded_tokenizer_and_info(tmp_path):
    _, tokenizer, vocab_info, checkpoint_dir = save_small_checkpoint(tmp_path)

    _, loaded_tokenizer, info = load_checkpoint(str(checkpoint_dir))

    text = "The server is responding slowly."

    assert loaded_tokenizer.encode(text) == tokenizer.encode(text)
    assert info["vocab"] == vocab_info
    assert info["training"] == TRAINING_INFO


def test_config_mismatch_is_rejected(tmp_path, monkeypatch):
    _, _, _, checkpoint_dir = save_small_checkpoint(tmp_path)

    monkeypatch.setattr(config, "d_model", 64)

    with pytest.raises(ValueError):
        load_checkpoint(str(checkpoint_dir))
