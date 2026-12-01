import argparse
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path

from src import config
from src.dataset import read_jsonl
from src.tokenizer_utils import get_vocab_info, load_tokenizer, train_tokenizer

SEED = 42
MAX_SRC_TOKENS = config.max_seq_len - 1  # 63 (leaves 1 spot for EOS)
MAX_TGT_TOKENS = config.max_seq_len - 2  # 62 (leaves 2 spots for BOS + EOS)


def load_and_clean(raw_path: str) -> list[dict]:
    """Reads raw JSONL and removes empty, invalid, and duplicate pairs."""
    seen = set()
    clean_pairs = []
    skipped = {"invalid": 0, "empty": 0, "duplicate": 0}

    with open(raw_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                print(f"[Line {line_num}] Invalid JSON skipped.")
                skipped["invalid"] += 1
                continue

            if not isinstance(record, dict) or "source" not in record or "target" not in record:
                print(f"[Line {line_num}] Missing 'source' or 'target' key.")
                skipped["invalid"] += 1
                continue

            src = str(record["source"]).strip()
            tgt = str(record["target"]).strip()

            if not src or not tgt:
                skipped["empty"] += 1
                continue

            pair_key = (src.lower(), tgt.lower())
            if pair_key in seen:
                skipped["duplicate"] += 1
                continue
            seen.add(pair_key)

            # Keep optional group_id if Nathan provides one, otherwise just source & target
            entry = {"source": src, "target": tgt}
            if "group_id" in record:
                entry["group_id"] = record["group_id"]
            clean_pairs.append(entry)

    print(f"Cleaned pairs: {len(clean_pairs)} valid | Skipped: {skipped}")
    return clean_pairs


def group_rewordings(pairs: list[dict]) -> list[list[dict]]:
    """
    Groups rewordings of the same sentence together so they stay in the same split.
    Uses 'group_id' if present; otherwise groups by normalized target text.
    """
    groups = defaultdict(list)
    for item in pairs:
        if "group_id" in item:
            key = str(item["group_id"])
        else:
            key = re.sub(r"[^\w\s]", "", item["target"].lower()).strip()
        groups[key].append({"source": item["source"], "target": item["target"]})
    return list(groups.values())


def split_groups(groups: list[list[dict]], seed: int = SEED):
    """Splits grouped pairs ~80/10/10 into train, validation, and test."""
    rng = random.Random(seed)
    rng.shuffle(groups)

    total = sum(len(g) for g in groups)
    train_cut = int(0.8 * total)
    val_cut = int(0.9 * total)

    train, val, test = [], [], []
    count = 0
    for group in groups:
        if count < train_cut:
            train.extend(group)
        elif count < val_cut:
            val.extend(group)
        else:
            test.extend(group)
        count += len(group)

    return train, val, test


def write_jsonl(path: str, rows: list[dict]):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def flag_long_pairs(splits: dict[str, list[dict]], tokenizer):
    """Flags any pairs that exceed config.max_seq_len (64 tokens including BOS/EOS)."""
    total_flagged = 0
    for split_name, rows in splits.items():
        for i, row in enumerate(rows):
            src_len = len(tokenizer.encode(row["source"]))
            tgt_len = len(tokenizer.encode(row["target"]))
            if src_len > MAX_SRC_TOKENS or tgt_len > MAX_TGT_TOKENS:
                total_flagged += 1
                print(
                    f"[FLAGGED - {split_name} #{i}] "
                    f"src={src_len + 1}/{config.max_seq_len}, tgt={tgt_len + 2}/{config.max_seq_len}: "
                    f"{row['source']}"
                )
    if total_flagged == 0:
        print(f"Length check passed: all pairs fit within {config.max_seq_len} tokens.")


def main():
    parser = argparse.ArgumentParser(description="Validate, split, and train tokenizer on sentence pairs.")
    parser.add_argument("--input", default="data/raw_pairs.jsonl", help="Path to raw JSONL pairs from Nathan")
    parser.add_argument("--out-dir", default="data", help="Output directory for splits and tokenizer")
    parser.add_argument("--vocab-size", type=int, default=2000, help="SentencePiece vocab size")
    parser.add_argument("--validate-only", action="store_true", help="Only validate a sample (e.g., 50-pair check)")
    args = parser.parse_args()

    clean_pairs = load_and_clean(args.input)

    if args.validate_only:
        # Useful for checking Nathan's 50-pair early sample using a temporary tokenizer
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            sample_path = os.path.join(tmp, "sample.jsonl")
            write_jsonl(sample_path, clean_pairs)
            prefix = os.path.join(tmp, "tok")
            train_tokenizer(sample_path, prefix, vocab_size=min(args.vocab_size, 1000))
            tok = load_tokenizer(prefix + ".model")
            flag_long_pairs({"sample": clean_pairs}, tok)
        return

    groups = group_rewordings(clean_pairs)
    train_rows, val_rows, test_rows = split_groups(groups)

    train_path = os.path.join(args.out_dir, "train.jsonl")
    val_path = os.path.join(args.out_dir, "validation.jsonl")
    test_path = os.path.join(args.out_dir, "test.jsonl")
    tok_prefix = os.path.join(args.out_dir, "tokenizer")

    write_jsonl(train_path, train_rows)
    write_jsonl(val_path, val_rows)
    write_jsonl(test_path, test_rows)
    print(f"Saved splits -> train: {len(train_rows)}, validation: {len(val_rows)}, test: {len(test_rows)}")

    # Train tokenizer on the train split ONLY
    train_tokenizer(train_path, tok_prefix, vocab_size=args.vocab_size)
    tokenizer = load_tokenizer(tok_prefix + ".model")
    print("Vocab info:", get_vocab_info(tokenizer))

    # Check token lengths across all 3 splits
    flag_long_pairs({"train": train_rows, "validation": val_rows, "test": test_rows}, tokenizer)

    # Verify "Done when" criteria: all 3 splits and tokenizer load cleanly
    assert len(read_jsonl(train_path)) == len(train_rows)
    assert len(read_jsonl(val_path)) == len(val_rows)
    assert len(read_jsonl(test_path)) == len(test_rows)
    print("Verification passed: all three splits and tokenizer loaded cleanly!")


if __name__ == "__main__":
    main()