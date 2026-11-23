import json

import torch
from torch.nn.utils.rnn import pad_sequence

from src import config


def read_jsonl(path):
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            pairs.append(json.loads(line))
    return pairs


def encode_pair(pair, tokenizer):
    bos_id = tokenizer.bos_id()
    eos_id = tokenizer.eos_id()

    # Long sentences are cut so they fit in max_seq_len, leaving room for BOS/EOS.
    source_ids = tokenizer.encode(pair["source"])[: config.max_seq_len - 1]
    target_ids = tokenizer.encode(pair["target"])[: config.max_seq_len - 2]

    source_ids = source_ids + [eos_id]
    target_ids = [bos_id] + target_ids + [eos_id]
    return source_ids, target_ids


def collate_batch(encoded_pairs, pad_id):
    source_list = []
    target_list = []
    for source_ids, target_ids in encoded_pairs:
        source_list.append(torch.tensor(source_ids, dtype=torch.long))
        target_list.append(torch.tensor(target_ids, dtype=torch.long))

    src_tokens = pad_sequence(source_list, batch_first=config.batch_first, padding_value=pad_id)
    tgt_tokens = pad_sequence(target_list, batch_first=config.batch_first, padding_value=pad_id)
    return src_tokens, tgt_tokens
