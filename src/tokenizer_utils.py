import json

import sentencepiece as spm


def train_tokenizer(train_path, model_prefix, vocab_size):
    sentences = []
    with open(train_path, encoding="utf-8") as f:
        for line in f:
            pair = json.loads(line)
            sentences.append(pair["source"])
            sentences.append(pair["target"])

    # The special token ids are chosen only here, when the tokenizer is trained.
    # Everywhere else must read them back with get_vocab_info.
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(sentences),
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        hard_vocab_limit=False,
        character_coverage=1.0,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        minloglevel=2,
    )


def load_tokenizer(model_path):
    return spm.SentencePieceProcessor(model_file=model_path)


def get_vocab_info(tokenizer):
    return {
        "vocab_size": tokenizer.get_piece_size(),
        "pad_id": tokenizer.pad_id(),
        "bos_id": tokenizer.bos_id(),
        "eos_id": tokenizer.eos_id(),
        "unk_id": tokenizer.unk_id(),
    }
