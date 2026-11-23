import json

import torch

from src import config
from src.dataset import collate_batch, encode_pair, read_jsonl
from tests.test_tokenizer_utils import FAKE_PAIRS, make_tokenizer


def test_read_jsonl(tmp_path):
    path = tmp_path / "pairs.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for pair in FAKE_PAIRS:
            f.write(json.dumps(pair) + "\n")

    assert read_jsonl(path) == FAKE_PAIRS


def test_encode_pair_special_tokens(tmp_path):
    tokenizer = make_tokenizer(tmp_path)

    source_ids, target_ids = encode_pair(FAKE_PAIRS[0], tokenizer)

    assert source_ids[-1] == tokenizer.eos_id()
    assert tokenizer.bos_id() not in source_ids
    assert target_ids[0] == tokenizer.bos_id()
    assert target_ids[-1] == tokenizer.eos_id()


def test_encode_pair_cuts_long_sentences(tmp_path):
    tokenizer = make_tokenizer(tmp_path)
    long_sentence = " ".join(["server"] * 100)
    pair = {"source": long_sentence, "target": long_sentence}

    source_ids, target_ids = encode_pair(pair, tokenizer)

    assert len(source_ids) == config.max_seq_len
    assert len(target_ids) == config.max_seq_len
    assert source_ids[-1] == tokenizer.eos_id()
    assert target_ids[-1] == tokenizer.eos_id()


def test_collate_batch_shapes_and_padding(tmp_path):
    tokenizer = make_tokenizer(tmp_path)
    pad_id = tokenizer.pad_id()
    encoded_pairs = [encode_pair(pair, tokenizer) for pair in FAKE_PAIRS[:3]]

    src_tokens, tgt_tokens = collate_batch(encoded_pairs, pad_id)

    longest_source = max(len(source_ids) for source_ids, _ in encoded_pairs)
    longest_target = max(len(target_ids) for _, target_ids in encoded_pairs)
    assert src_tokens.shape == (3, longest_source)
    assert tgt_tokens.shape == (3, longest_target)
    assert src_tokens.dtype == torch.long
    assert tgt_tokens.dtype == torch.long

    for row, (source_ids, _) in enumerate(encoded_pairs):
        assert src_tokens[row, : len(source_ids)].tolist() == source_ids
        assert (src_tokens[row, len(source_ids) :] == pad_id).all()
