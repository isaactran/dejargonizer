import argparse

import torch

from src import config
from src.checkpoint import load_checkpoint


def greedy_decode(model, tokenizer, sentence):
    model.eval()
    device = next(model.parameters()).device
    bos_id = tokenizer.bos_id()
    eos_id = tokenizer.eos_id()

    source_ids = tokenizer.encode(sentence)[: config.max_seq_len - 1] + [eos_id]
    src_tokens = torch.tensor([source_ids], dtype=torch.long, device=device)

    output_ids = [bos_id]
    with torch.no_grad():
        for _ in range(config.max_seq_len - 1):
            tgt_input_tokens = torch.tensor([output_ids], dtype=torch.long, device=device)
            logits = model(src_tokens, tgt_input_tokens)

            # Only the scores at the last position are the guess for the next token.
            next_id = logits[0, -1].argmax().item()
            if next_id == eos_id:
                break
            output_ids.append(next_id)

    return tokenizer.decode(output_ids[1:])


def main():
    parser = argparse.ArgumentParser(description="Simplify a technical sentence.")
    parser.add_argument(
        "sentence",
        nargs="?",
        help="the sentence to simplify; leave it out to type sentences one at a time",
    )
    parser.add_argument("--checkpoint_dir", default="checkpoints")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer, info = load_checkpoint(args.checkpoint_dir, device=device)

    if args.sentence:
        print(greedy_decode(model, tokenizer, args.sentence))
        return

    print("Type a sentence and press Enter. Press Enter on an empty line to quit.")
    while True:
        sentence = input("> ").strip()
        if sentence == "":
            break
        print(greedy_decode(model, tokenizer, sentence))


if __name__ == "__main__":
    main()
