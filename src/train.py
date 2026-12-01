import argparse
import os
import tempfile

import torch
from torch.nn import functional as F

from src import config
from src.dataset import collate_batch, encode_pair, read_jsonl
from src.decoder import Decoder
from src.encoder import Encoder
from src.tokenizer_utils import get_vocab_info, load_tokenizer, train_tokenizer
from src.translate import greedy_decode
from src.transformer import Seq2SeqTransformer
from torch.utils.data import DataLoader
from src.checkpoint import save_checkpoint


def shift_target(tgt_tokens):
    tgt_input_tokens = tgt_tokens[:, :-1]
    tgt_output_tokens = tgt_tokens[:, 1:]
    return tgt_input_tokens, tgt_output_tokens


def compute_loss(logits, tgt_output_tokens, pad_id):
    vocab_size = logits.shape[-1]
    # cross_entropy wants one row per token, so [B, T, vocab_size] becomes [B*T, vocab_size].
    return F.cross_entropy(
        logits.reshape(-1, vocab_size),
        tgt_output_tokens.reshape(-1),
        ignore_index=pad_id,
    )


def train_step(model, optimizer, src_tokens, tgt_tokens, pad_id):
    model.train()
    tgt_input_tokens, tgt_output_tokens = shift_target(tgt_tokens)

    logits = model(src_tokens, tgt_input_tokens)
    loss = compute_loss(logits, tgt_output_tokens, pad_id)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


def make_dataloader(encoded_pairs, pad_id, shuffle):
    return DataLoader(
        encoded_pairs,
        batch_size=config.batch_size,
        shuffle=shuffle,
        collate_fn=lambda batch: collate_batch(batch, pad_id),
    )


def evaluate_loss(model, dataloader, pad_id, device="cpu"):
    model.eval()
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for src_tokens, tgt_tokens in dataloader:
            src_tokens = src_tokens.to(device)
            tgt_tokens = tgt_tokens.to(device)

            tgt_input_tokens, tgt_output_tokens = shift_target(tgt_tokens)
            logits = model(src_tokens, tgt_input_tokens)

            loss = compute_loss(logits, tgt_output_tokens, pad_id)

            total_loss += loss.item()
            num_batches += 1
    return total_loss / num_batches


def train_model(
    train_path,
    validation_path,
    tokenizer_path,
    checkpoint_dir="checkpoints",
    log_path="results/training_log.csv",
    device=None,
):
    # use GPU to train if available
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on {device}")
    # -- Setup --
    torch.manual_seed(0)

    tokenizer = load_tokenizer(tokenizer_path)
    vocab_info = get_vocab_info(tokenizer)
    pad_id = vocab_info["pad_id"]

    # read pairs and turn them into token ids
    train_pairs = [encode_pair(pair, tokenizer) for pair in read_jsonl(train_path)]
    validation_pairs = [
        encode_pair(pair, tokenizer) for pair in read_jsonl(validation_path)
    ]

    # create loaders and fresh model
    train_loader = make_dataloader(train_pairs, pad_id, shuffle=True)
    validation_loader = make_dataloader(validation_pairs, pad_id, shuffle=False)

    model = Seq2SeqTransformer(
        vocab_info["vocab_size"],
        pad_id,
        Encoder(vocab_info["vocab_size"]),
        Decoder(vocab_info["vocab_size"]),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    # start log
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log_file:
        log_file.write("epoch,train_loss,val_loss\n")

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    # -- Epoch loop --
    for epoch in range(1, config.num_epochs + 1):
        total_train_loss = 0.0
        for src_tokens, tgt_tokens in train_loader:
            src_tokens = src_tokens.to(device)
            tgt_tokens = tgt_tokens.to(device)
            total_train_loss += train_step(
                model, optimizer, src_tokens, tgt_tokens, pad_id
            )

        train_loss = total_train_loss / len(train_loader)
        val_loss = evaluate_loss(model, validation_loader, pad_id, device)

        with open(log_path, "a", encoding="utf-8") as log_file:
            log_file.write(f"{epoch},{train_loss:.4f},{val_loss:.4f}\n")
        print(f"epoch {epoch}: train_loss {train_loss:.4f}, val_loss {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            training_info = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "learning_rate": config.learning_rate,
                "batch_size": config.batch_size,
                "train_file": train_path,
                "validation_file": validation_path,
            }
            save_checkpoint(
                model, tokenizer_path, vocab_info, training_info, checkpoint_dir
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                print(
                    f"Stopping early: no improvement for {epochs_without_improvement} epochs"
                )
                break
    return best_val_loss


def run_ten_pair_experiment(
    pairs_path="data/ten_pairs.jsonl",
    results_path="results/ten_pairs_experiment.txt",
    num_steps=300,
):
    torch.manual_seed(0)
    pairs = read_jsonl(pairs_path)

    with tempfile.TemporaryDirectory() as tmp_dir:
        model_prefix = os.path.join(tmp_dir, "tokenizer")
        train_tokenizer(pairs_path, model_prefix, vocab_size=4000)
        tokenizer = load_tokenizer(model_prefix + ".model")
    info = get_vocab_info(tokenizer)

    encoded_pairs = [encode_pair(pair, tokenizer) for pair in pairs]
    src_tokens, tgt_tokens = collate_batch(encoded_pairs, info["pad_id"])

    model = Seq2SeqTransformer(
        info["vocab_size"],
        info["pad_id"],
        Encoder(info["vocab_size"]),
        Decoder(info["vocab_size"]),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    lines = [
        f"Ten pair experiment: {len(pairs)} pairs, {num_steps} steps, "
        f"learning_rate {config.learning_rate}, vocab_size {info['vocab_size']}",
        "",
        "Loss per step:",
    ]
    for step in range(1, num_steps + 1):
        loss = train_step(model, optimizer, src_tokens, tgt_tokens, info["pad_id"])
        lines.append(f"step {step}: loss {loss:.4f}")
        if step % 25 == 0:
            print(f"step {step}: loss {loss:.4f}")

    lines.append("")
    lines.append("Greedy decoding on the same 10 pairs:")
    num_correct = 0
    for pair in pairs:
        output = greedy_decode(model, tokenizer, pair["source"])
        is_correct = output == pair["target"]
        if is_correct:
            num_correct += 1
        lines.append("")
        lines.append(f"source:   {pair['source']}")
        lines.append(f"expected: {pair['target']}")
        lines.append(f"got:      {output}")
        lines.append(f"match:    {is_correct}")

    lines.append("")
    lines.append(f"Exact matches: {num_correct} out of {len(pairs)}")
    print(f"Exact matches: {num_correct} out of {len(pairs)}")

    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved to {results_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the dejargonizer.")
    parser.add_argument(
        "mode",
        choices=["train", "ten-pairs"],
        help="train: full dataset; ten-pairs: 10-pair memorization check",
    )
    args = parser.parse_args()

    if args.mode == "ten-pairs":
        run_ten_pair_experiment()
    else:
        train_model(
            "data/train.jsonl",
            "data/validation.jsonl",
            "data/tokenizer.model",
            checkpoint_dir="checkpoints/dejargonizer",
            log_path="results/dejargonizer_log.csv",
        )
