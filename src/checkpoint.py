import os
import shutil
import torch
from src import config

from src.decoder import Decoder
from src.encoder import Encoder
from src.tokenizer_utils import load_tokenizer
from src.transformer import Seq2SeqTransformer


def current_config():
    return {
        "d_model": config.d_model,
        "nhead": config.nhead,
        "num_encoder_layers": config.num_encoder_layers,
        "num_decoder_layers": config.num_decoder_layers,
        "dropout": config.dropout,
        "dim_feedforward": config.dim_feedforward,
        "max_seq_len": config.max_seq_len,
        "batch_first": config.batch_first,
    }


def save_checkpoint(
    model, tokenizer_path, vocab_info, training_info, checkpoint_dir="checkpoints"
):
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint = {
        "format_version": 1,
        "model_state": model.state_dict(),
        "config": current_config(),
        "vocab": vocab_info,
        "training": training_info,
    }

    torch.save(checkpoint, os.path.join(checkpoint_dir, "model.pt"))

    shutil.copyfile(tokenizer_path, os.path.join(checkpoint_dir, "tokenizer.model"))


def load_checkpoint(checkpoint_dir="checkpoints", device="cpu"):

    # Open saved directory and loadcheckpoint with torch
    checkpoint = torch.load(
        os.path.join(checkpoint_dir, "model.pt"), map_location=device, weights_only=True
    )

    # Raise an error if config files do not match
    if checkpoint["config"] != current_config():
        raise ValueError(
            f"Checkpoint settings {checkpoint['config']} do not match config.py {current_config()}"
        )

    # Build empty untrained model
    vocab = checkpoint["vocab"]
    model = Seq2SeqTransformer(
        vocab["vocab_size"],
        vocab["pad_id"],
        Encoder(vocab["vocab_size"]),
        Decoder(vocab["vocab_size"]),
    )

    # load our model
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    tokenizer = load_tokenizer(os.path.join(checkpoint_dir, "tokenizer.model"))

    # return it
    info = {"vocab": vocab, "training": checkpoint["training"]}
    return model, tokenizer, info
