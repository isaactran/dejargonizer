from src.decoder import Decoder
from src.encoder import Encoder
from src.tokenizer_utils import get_vocab_info
from src.translate import greedy_decode
from src.transformer import Seq2SeqTransformer
from tests.test_tokenizer_utils import make_tokenizer


def test_greedy_decode_returns_text(tmp_path):
    tokenizer = make_tokenizer(tmp_path)
    info = get_vocab_info(tokenizer)
    model = Seq2SeqTransformer(
        info["vocab_size"],
        info["pad_id"],
        Encoder(info["vocab_size"]),
        Decoder(info["vocab_size"]),
    )

    result = greedy_decode(model, tokenizer, "The server is experiencing elevated latency.")

    assert isinstance(result, str)
