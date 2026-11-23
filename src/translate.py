import torch

from src import config


def greedy_decode(model, tokenizer, sentence):
    model.eval()
    bos_id = tokenizer.bos_id()
    eos_id = tokenizer.eos_id()

    source_ids = tokenizer.encode(sentence)[: config.max_seq_len - 1] + [eos_id]
    src_tokens = torch.tensor([source_ids], dtype=torch.long)

    output_ids = [bos_id]
    with torch.no_grad():
        for _ in range(config.max_seq_len - 1):
            tgt_input_tokens = torch.tensor([output_ids], dtype=torch.long)
            logits = model(src_tokens, tgt_input_tokens)

            # Only the scores at the last position are the guess for the next token.
            next_id = logits[0, -1].argmax().item()
            if next_id == eos_id:
                break
            output_ids.append(next_id)

    return tokenizer.decode(output_ids[1:])
