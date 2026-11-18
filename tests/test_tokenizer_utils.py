import json

from src.tokenizer_utils import get_vocab_info, load_tokenizer, train_tokenizer

FAKE_PAIRS = [
    {"source": "The server is experiencing elevated latency.", "target": "The server is responding more slowly than usual."},
    {"source": "The application encountered a deadlock during concurrent execution.", "target": "The application got stuck because operations were waiting for each other."},
    {"source": "The database query returned a null reference exception.", "target": "The database search failed because something was missing."},
    {"source": "The cache was invalidated after the deployment.", "target": "The saved data was cleared after the update."},
    {"source": "The function has exponential time complexity.", "target": "The function gets very slow as the input grows."},
    {"source": "The network packet was dropped due to congestion.", "target": "The message was lost because the network was too busy."},
    {"source": "The process was terminated after a memory leak.", "target": "The program was stopped because it kept using more memory."},
    {"source": "The algorithm converges after several iterations.", "target": "The method settles on an answer after a few tries."},
    {"source": "The API request was throttled by the rate limiter.", "target": "The request was slowed down because too many were sent."},
    {"source": "The model overfits the training data.", "target": "The model memorizes the examples instead of learning."},
]


def make_tokenizer(tmp_path):
    train_path = tmp_path / "train.jsonl"
    with open(train_path, "w", encoding="utf-8") as f:
        for pair in FAKE_PAIRS:
            f.write(json.dumps(pair) + "\n")

    model_prefix = str(tmp_path / "tokenizer")
    train_tokenizer(train_path, model_prefix, vocab_size=4000)
    return load_tokenizer(model_prefix + ".model")


def test_encode_decode(tmp_path):
    tokenizer = make_tokenizer(tmp_path)
    text = "The server is responding slowly."

    ids = tokenizer.encode(text)

    assert all(isinstance(token_id, int) for token_id in ids)
    assert tokenizer.decode(ids) == text


def test_vocab_info(tmp_path):
    tokenizer = make_tokenizer(tmp_path)

    info = get_vocab_info(tokenizer)
    special_ids = [info["pad_id"], info["bos_id"], info["eos_id"], info["unk_id"]]

    assert len(set(special_ids)) == 4
    assert info["vocab_size"] > 4
