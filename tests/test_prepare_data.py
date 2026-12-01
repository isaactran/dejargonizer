import json
from scripts.prepare_data import (
    flag_long_pairs,
    group_rewordings,
    load_and_clean,
    split_groups,
    write_jsonl,
)
from src.dataset import read_jsonl
from src.tokenizer_utils import load_tokenizer, train_tokenizer


def test_load_and_clean_removes_invalid_empty_and_duplicates(tmp_path):
    raw_file = tmp_path / "raw.jsonl"
    lines = [
        json.dumps({"source": "High latency.", "target": "Slow response."}),
        json.dumps({"source": "high latency.", "target": "slow response."}),  # duplicate
        json.dumps({"source": "", "target": "Empty source."}),  # empty
        json.dumps({"source": "Valid unchanged.", "target": "Valid unchanged."}),
        "not valid json",  # invalid JSON
        json.dumps({"wrong_key": "oops"}),  # missing keys
    ]
    raw_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cleaned = load_and_clean(str(raw_file))

    assert len(cleaned) == 2
    assert cleaned[0] == {"source": "High latency.", "target": "Slow response."}
    assert cleaned[1] == {"source": "Valid unchanged.", "target": "Valid unchanged."}


def test_grouped_split_keeps_rewordings_together():
    pairs = [
        {"source": f"Technical phrasing {i} for latency.", "target": "The server is slow."}
        for i in range(5)
    ] + [
        {"source": f"Technical phrasing {i} for deadlock.", "target": "The app got stuck."}
        for i in range(5)
    ]

    groups = group_rewordings(pairs)
    assert len(groups) == 2

    train, val, test = split_groups(groups, seed=42)
    # Every rewording of a target must land in the exact same split
    for split in (train, val, test):
        targets = {row["target"] for row in split}
        if "The server is slow." in targets:
            assert sum(1 for r in split if r["target"] == "The server is slow.") == 5
        if "The app got stuck." in targets:
            assert sum(1 for r in split if r["target"] == "The app got stuck.") == 5


def test_end_to_end_splits_and_tokenizer_load(tmp_path):
    raw_file = tmp_path / "raw.jsonl"
    sample_pairs = [
        {"source": f"Technical term {i} in system.", "target": f"Simple term {i} in system."}
        for i in range(20)
    ]
    write_jsonl(str(raw_file), sample_pairs)

    cleaned = load_and_clean(str(raw_file))
    train_rows, val_rows, test_rows = split_groups(group_rewordings(cleaned))

    train_path = tmp_path / "train.jsonl"
    val_path = tmp_path / "validation.jsonl"
    test_path = tmp_path / "test.jsonl"
    tok_prefix = str(tmp_path / "tokenizer")

    write_jsonl(str(train_path), train_rows)
    write_jsonl(str(val_path), val_rows)
    write_jsonl(str(test_path), test_rows)
    train_tokenizer(str(train_path), tok_prefix, vocab_size=500)

    # Verify "Done when" criteria
    assert len(read_jsonl(train_path)) == len(train_rows)
    assert len(read_jsonl(val_path)) == len(val_rows)
    assert len(read_jsonl(test_path)) == len(test_rows)
    tok = load_tokenizer(tok_prefix + ".model")
    assert tok.get_piece_size() > 4